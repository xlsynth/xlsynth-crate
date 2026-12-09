// SPDX-License-Identifier: Apache-2.0

//! Align transitive features across standalone fuzz workspaces so Cargo can
//! reuse compiled PIR dependencies in a shared target directory.
//! Leave serde_json/arbitrary_precision to MCMC because it changes number handling.
