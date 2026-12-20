// SPDX-License-Identifier: Apache-2.0

//! Test that the current package version reflected in Cargo.toml is more than
//! the released version -- this helps make sure we bump the version
//! appropriately after a release is performed. A tagged publish workflow may
//! allow equality for an exact version so a partial release can be resumed.
//!
//! This is done for all released crates in the workspace.

use std::collections::BTreeMap;

const USER_AGENT: &str = "xlsynth_crate_unit_test";
const XLSYNTH_PUBLISH_VERSION: &str = "XLSYNTH_PUBLISH_VERSION";

fn get_workspace_root() -> std::path::PathBuf {
    let workspace_dir = cargo_metadata::MetadataCommand::new()
        .exec()
        .unwrap()
        .workspace_root;
    workspace_dir.into()
}

/// Fetches the local version of a package given the path to a `Cargo.toml`
/// file.
fn fetch_local_version(dirpath: &std::path::Path) -> Result<String, Box<dyn std::error::Error>> {
    let cargo_toml = std::fs::read_to_string(dirpath.join("Cargo.toml"))?;
    let cargo_toml: toml::Value = toml::from_str(&cargo_toml)?;
    let version = cargo_toml["package"]["version"]
        .as_str()
        .ok_or_else(|| {
            format!(
                "Failed to parse local version: {}",
                cargo_toml["package"]["version"]
            )
        })?
        .to_string();
    Ok(version)
}

/// Builds a map from (major, minor) -> latest released patch for that pair.
///
/// Yanked versions are ignored.
fn get_latest_patch_versions(
    crate_name: &str,
) -> Result<BTreeMap<(u64, u64), u64>, Box<dyn std::error::Error>> {
    let url = format!("https://crates.io/api/v1/crates/{crate_name}");
    let mut response = match ureq::get(&url).header("User-Agent", USER_AGENT).call() {
        Ok(response) => response,
        Err(ureq::Error::StatusCode(404)) => {
            // First-time publish case: the crate is not yet present on
            // crates.io, so there are no released versions to
            // compare against.
            return Ok(BTreeMap::new());
        }
        Err(ureq::Error::StatusCode(status)) => {
            return Err(Box::new(std::io::Error::other(format!(
                "Unexpected HTTP status {status} from crates.io for {crate_name}"
            ))));
        }
        Err(e) => {
            return Err(Box::new(std::io::Error::other(format!(
                "Failed to fetch crates.io metadata for {crate_name}: {e}"
            ))));
        }
    };
    let body_str = response.body_mut().read_to_string()?;
    let data = body_str.as_bytes();

    let response: serde_json::Value = serde_json::from_slice(data)?;
    log::trace!("Response: {response:?}");
    let versions = response["versions"].as_array().ok_or_else(|| {
        // If crates.io changes response shape (or we hit some proxy), surface
        // the full response to help debug CI issues.
        std::io::Error::other(format!(
            "Failed to parse versions array from crates.io response for {crate_name}; response={response:?}"
        ))
    })?;

    let mut mm_to_patch: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for v in versions {
        let is_yanked = v["yanked"].as_bool().unwrap_or(false);
        if is_yanked {
            continue;
        }
        let num = match v["num"].as_str() {
            Some(s) => s,
            None => continue,
        };
        let parsed = match semver::Version::parse(num) {
            Ok(ver) => ver,
            Err(_) => continue,
        };
        let key = (parsed.major, parsed.minor);
        let patch = parsed.patch;
        mm_to_patch
            .entry(key)
            .and_modify(|p| *p = (*p).max(patch))
            .or_insert(patch);
    }
    log::debug!("Latest patch versions: {mm_to_patch:?}");
    Ok(mm_to_patch)
}

fn validate_local_version_is_latest_patch_version(
    crate_name: &str,
    workspace_path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    // Fetch the newest version for logging continuity with previous behavior.
    let local_version = fetch_local_version(workspace_path)?;

    log::info!("crate: {crate_name} local_version: {local_version}");
    let latest_patches = get_latest_patch_versions(crate_name)?;
    let publish_version = std::env::var(XLSYNTH_PUBLISH_VERSION).ok();
    validate_local_version_against_latest_patches(
        &local_version,
        &latest_patches,
        publish_version.as_deref(),
    )
}

fn validate_local_version_against_latest_patches(
    local_version: &str,
    latest_patches: &BTreeMap<(u64, u64), u64>,
    publish_version: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let local_semver = semver::Version::parse(local_version)?;
    if let Some(max_patch) = latest_patches.get(&(local_semver.major, local_semver.minor)) {
        if local_semver.patch > *max_patch
            || (local_semver.patch == *max_patch && publish_version == Some(local_version))
        {
            Ok(())
        } else {
            Err(Box::new(std::io::Error::other(format!(
                "Local version {local_version} must have a patch greater than any released {major}.{minor}.x (max released patch is {max_patch})",
                major = local_semver.major,
                minor = local_semver.minor,
                max_patch = max_patch
            ))))
        }
    } else {
        // No released versions for this major.minor; vacuously the latest
        // patch.
        Ok(())
    }
}

fn latest_patches(major: u64, minor: u64, patch: u64) -> BTreeMap<(u64, u64), u64> {
    BTreeMap::from([((major, minor), patch)])
}

#[test]
fn test_equal_patch_is_rejected_without_publish_version() {
    let error =
        validate_local_version_against_latest_patches("0.52.0", &latest_patches(0, 52, 0), None)
            .unwrap_err();

    assert!(
        error
            .to_string()
            .contains("Local version 0.52.0 must have a patch greater")
    );
}

#[test]
fn test_equal_patch_is_accepted_for_exact_publish_version() {
    validate_local_version_against_latest_patches(
        "0.52.0",
        &latest_patches(0, 52, 0),
        Some("0.52.0"),
    )
    .unwrap();
}

#[test]
fn test_equal_patch_is_rejected_for_mismatched_publish_version() {
    validate_local_version_against_latest_patches(
        "0.52.0",
        &latest_patches(0, 52, 0),
        Some("0.52.1"),
    )
    .unwrap_err();
}

#[test]
fn test_older_patch_is_rejected_for_exact_publish_version() {
    validate_local_version_against_latest_patches(
        "0.52.0",
        &latest_patches(0, 52, 1),
        Some("0.52.0"),
    )
    .unwrap_err();
}

#[test]
fn test_xlsynth_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth");
    validate_local_version_is_latest_patch_version("xlsynth", workspace_path.as_path()).unwrap();
}

#[test]
fn test_xlsynth_sys_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-sys");
    validate_local_version_is_latest_patch_version("xlsynth-sys", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_xlsynth_aug_opt_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-aug-opt");
    validate_local_version_is_latest_patch_version("xlsynth-aug-opt", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_xlsynth_pir_opt_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-pir-opt");
    validate_local_version_is_latest_patch_version("xlsynth-pir-opt", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_xlsynth_bx_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-bx");
    validate_local_version_is_latest_patch_version("xlsynth-bx", workspace_path.as_path()).unwrap();
}

#[test]
fn test_xlsynth_bx_stdlib_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-bx-stdlib");
    validate_local_version_is_latest_patch_version("xlsynth-bx-stdlib", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_xlsynth_driver_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-driver");
    validate_local_version_is_latest_patch_version("xlsynth-driver", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_xlsynth_vast_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-vast");
    validate_local_version_is_latest_patch_version("xlsynth-vast", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_xlsynth_ir_value_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-ir-value");
    validate_local_version_is_latest_patch_version("xlsynth-ir-value", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_xlsynth_vastly_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-vastly");
    validate_local_version_is_latest_patch_version("xlsynth-vastly", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_xlsynth_mcmc_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-mcmc");
    validate_local_version_is_latest_patch_version("xlsynth-mcmc", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_xlsynth_mcmc_pir_crate_version() {
    let _ = env_logger::builder().is_test(true).try_init();
    if std::env::var("CARGO_NET_OFFLINE").is_ok() {
        eprintln!("CARGO_NET_OFFLINE set - skipping network dependent test");
        return;
    }
    let workspace_root = get_workspace_root();
    let workspace_path = workspace_root.join("xlsynth-mcmc-pir");
    validate_local_version_is_latest_patch_version("xlsynth-mcmc-pir", workspace_path.as_path())
        .unwrap();
}

#[test]
fn test_crate_versions_are_equal() {
    let _ = env_logger::builder().is_test(true).try_init();
    let workspace_root = get_workspace_root();
    let released_crate_dirs = [
        workspace_root.join("xlsynth"),
        workspace_root.join("xlsynth-sys"),
        workspace_root.join("xlsynth-vast"),
        workspace_root.join("xlsynth-ir-value"),
        workspace_root.join("xlsynth-vastly"),
        workspace_root.join("xlsynth-aug-opt"),
        workspace_root.join("xlsynth-pir-opt"),
        workspace_root.join("xlsynth-bx"),
        workspace_root.join("xlsynth-bx-ls"),
        workspace_root.join("xlsynth-bx-stdlib"),
        workspace_root.join("xlsynth-driver"),
        workspace_root.join("xlsynth-mcmc"),
        workspace_root.join("xlsynth-mcmc-pir"),
    ];
    let mut local_versions = vec![];
    for dir in released_crate_dirs {
        local_versions.push(fetch_local_version(dir.as_path()).unwrap());
    }
    // Check all the local versions are the same.
    let first_version = &local_versions[0];
    for version in &local_versions[1..] {
        assert_eq!(version, first_version);
    }
}
