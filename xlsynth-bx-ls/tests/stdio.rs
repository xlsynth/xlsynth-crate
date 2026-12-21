// SPDX-License-Identifier: Apache-2.0

use std::error::Error;
use std::fs;
use std::io::{self, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use lsp_server::{Message, Notification, Request, Response};
use lsp_types::{
    DiagnosticSeverity, FileChangeType, Position, PublishDiagnosticsParams, Range, Url,
};
use serde_json::{Value, json};
use tempfile::tempdir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;
const TIMEOUT: Duration = Duration::from_secs(30);

/// An editor connected to a real server process over LSP-framed stdio.
struct Editor {
    child: Child,
    messages: Receiver<io::Result<Message>>,
}

impl Editor {
    fn start(workspace: &Url, options: Value, watch_files: bool) -> TestResult<Self> {
        let mut child = Command::new(env!("CARGO_BIN_EXE_xlsynth-bx-ls"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdout = BufReader::new(child.stdout.take().expect("piped stdout"));
        let (sender, messages) = mpsc::channel();
        thread::spawn(move || {
            while let Some(result) = Message::read(&mut stdout).transpose() {
                let failed = result.is_err();
                if sender.send(result).is_err() || failed {
                    break;
                }
            }
        });
        let mut editor = Self { child, messages };
        let init = editor.request(
            1,
            "initialize",
            json!({
                "processId": null,
                "rootUri": workspace,
                "capabilities": {
                    "textDocument": {
                        "publishDiagnostics": { "versionSupport": true },
                        "synchronization": { "didSave": true }
                    },
                    "workspace": { "didChangeWatchedFiles": { "dynamicRegistration": watch_files } }
                },
                "initializationOptions": options
            }),
        )?;
        let capabilities = &init.result.ok_or("missing initialize result")?["capabilities"];
        for provider in [
            "definitionProvider",
            "typeDefinitionProvider",
            "hoverProvider",
            "referencesProvider",
            "documentSymbolProvider",
        ] {
            assert_eq!(capabilities[provider], true, "{provider}");
        }
        let sync = &capabilities["textDocumentSync"];
        if sync.is_object() {
            assert_eq!(sync["openClose"], true);
            assert_eq!(sync["change"], 1);
        } else {
            assert_eq!(sync, 1);
        }
        editor.notify("initialized", json!({}))?;
        Ok(editor)
    }

    fn watcher_registration(&self) -> TestResult<Request> {
        let request = self.receive(|message| match message {
            Message::Request(request) if request.method == "client/registerCapability" => {
                Some(request)
            }
            _ => None,
        })?;
        let registrations = request.params["registrations"]
            .as_array()
            .ok_or("missing registrations")?;
        assert!(
            registrations
                .iter()
                .any(|r| r["method"] == "workspace/didChangeWatchedFiles")
        );
        Ok(request)
    }

    fn send(&mut self, message: Message) -> io::Result<()> {
        message.write(self.child.stdin.as_mut().expect("piped stdin"))
    }

    fn notify(&mut self, method: &str, params: Value) -> io::Result<()> {
        self.send(Notification::new(method.into(), params).into())
    }

    /// Ignore unrelated notifications until the expected publication or reply
    /// arrives.
    fn receive<T>(&self, select: impl Fn(Message) -> Option<T>) -> TestResult<T> {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let message = self.messages.recv_timeout(remaining)??;
            if let Some(selected) = select(message) {
                return Ok(selected);
            }
        }
    }

    fn request(&mut self, id: i32, method: &str, params: Value) -> TestResult<Response> {
        self.send(Request::new(id.into(), method.into(), params).into())?;
        let response = self.receive(|message| match message {
            Message::Response(response) if response.id == id.into() => Some(response),
            _ => None,
        })?;
        assert!(response.error.is_none(), "{method} failed: {response:?}");
        Ok(response)
    }

    fn open(&mut self, uri: &Url, version: i32, text: &str) -> io::Result<()> {
        self.notify(
            "textDocument/didOpen",
            json!({
                "textDocument": { "uri": uri, "languageId": "bx", "version": version, "text": text }
            }),
        )
    }

    fn change(&mut self, uri: &Url, version: i32, text: &str) -> io::Result<()> {
        self.notify(
            "textDocument/didChange",
            json!({
                "textDocument": { "uri": uri, "version": version },
                "contentChanges": [{ "text": text }]
            }),
        )
    }

    fn close(&mut self, uri: &Url) -> io::Result<()> {
        self.notify(
            "textDocument/didClose",
            json!({ "textDocument": { "uri": uri } }),
        )
    }

    fn watched_file(&mut self, uri: &Url, event: FileChangeType) -> io::Result<()> {
        self.notify(
            "workspace/didChangeWatchedFiles",
            json!({ "changes": [{ "uri": uri, "type": event }] }),
        )
    }

    fn diagnostics(&self, uri: &Url) -> TestResult<PublishDiagnosticsParams> {
        let params = self.receive(|message| match message {
            Message::Notification(n)
                if n.method == "textDocument/publishDiagnostics"
                    && n.params["uri"] == uri.as_str() =>
            {
                Some(n.params)
            }
            _ => None,
        })?;
        Ok(serde_json::from_value(params)?)
    }

    fn shutdown(mut self) -> TestResult {
        let response = self.request(2, "shutdown", Value::Null)?;
        assert_eq!(response.result.unwrap_or(Value::Null), Value::Null);
        self.exit()
    }

    fn exit(mut self) -> TestResult {
        self.notify("exit", Value::Null)?;
        // Keep stdin open to verify that the exit notification terminates the
        // process.
        let deadline = Instant::now() + TIMEOUT;
        loop {
            if let Some(status) = self.child.try_wait()? {
                assert!(status.success(), "xlsynth-bx-ls exited with {status}");
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err("xlsynth-bx-ls did not exit after shutdown".into());
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for Editor {
    fn drop(&mut self) {
        // Reap the subprocess even if a receive times out or an assertion
        // fails.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn unsaved_import_changes_recheck_the_root_and_close_restores_disk() -> TestResult {
    let project = tempdir()?;
    let libs = tempdir()?;
    let workspace = Url::from_directory_path(project.path()).expect("absolute workspace path");
    let root = Url::from_file_path(project.path().join("circuit.bx")).expect("absolute root path");
    let device_path = libs.path().join("device.bx");
    let device = Url::from_file_path(&device_path).expect("absolute import path");
    let saved = "pub block stage(clk, x: u8) -> u8 { reg q: u8; q := x; q }";
    let incompatible = saved.replace("u8", "u16");
    fs::write(&device_path, saved)?;
    let mut editor = Editor::start(&workspace, json!({ "importPaths": [libs.path()] }), false)?;
    editor.open(
        &root,
        12,
        r#"use device::stage;
pub block circuit(clk, x: u8) -> u8 { let y = stage(x); y }"#,
    )?;
    let first = editor.diagnostics(&root)?;
    assert_eq!(first.version, Some(12));
    assert!(first.diagnostics.is_empty(), "{first:?}");

    editor.open(&device, 20, &incompatible)?;
    let broken = editor.diagnostics(&root)?;
    assert_eq!(broken.version, Some(12));
    let [error] = broken.diagnostics.as_slice() else {
        panic!("expected one error at the stage call: {broken:?}");
    };
    assert_eq!(error.severity, Some(DiagnosticSeverity::ERROR));
    assert_eq!(
        error.range,
        Range::new(Position::new(1, 46), Position::new(1, 54))
    );

    editor.change(&device, 21, saved)?;
    let repaired = editor.diagnostics(&root)?;
    assert_eq!(repaired.version, Some(12));
    assert!(repaired.diagnostics.is_empty(), "{repaired:?}");

    editor.change(&device, 22, &incompatible)?;
    let broken_again = editor.diagnostics(&root)?;
    assert_eq!(broken_again, broken);
    editor.close(&device)?;
    let restored = editor.diagnostics(&root)?;
    assert_eq!(restored, first);
    editor.shutdown()
}

#[test]
fn diagnostic_positions_use_utf16_and_document_versions_track_edits() -> TestResult {
    let project = tempdir()?;
    let workspace = Url::from_directory_path(project.path()).expect("absolute workspace path");
    let uri = workspace.join("editor file.bx")?;
    let mut editor = Editor::start(&workspace, json!({}), false)?;
    editor.open(&uri, 3, "// heading\r\n/* 🧪 */ 😿")?;
    let syntax = editor.diagnostics(&uri)?;
    assert_eq!(syntax.version, Some(3));
    let [error] = syntax.diagnostics.as_slice() else {
        panic!("expected one syntax diagnostic: {syntax:?}");
    };
    assert_eq!(error.severity, Some(DiagnosticSeverity::ERROR));
    assert_eq!(
        error.range,
        Range::new(Position::new(1, 9), Position::new(1, 11))
    );
    assert_eq!(error.message, "unexpected character");

    editor.change(&uri, 4, "pub block leaf(x: u8) -> u8 { x }")?;
    let checked = editor.diagnostics(&uri)?;
    assert_eq!(checked.version, Some(4));
    let [warning] = checked.diagnostics.as_slice() else {
        panic!("expected one combinational block warning: {checked:?}");
    };
    assert_eq!(warning.severity, Some(DiagnosticSeverity::WARNING));
    assert_eq!(
        warning.range,
        Range::new(Position::new(0, 10), Position::new(0, 14))
    );
    editor.close(&uri)?;
    assert!(editor.diagnostics(&uri)?.diagnostics.is_empty());
    editor.shutdown()
}

#[test]
fn watched_import_creation_dslx_edits_and_deletion_recheck_the_root() -> TestResult {
    let project = tempdir()?;
    let workspace = Url::from_directory_path(project.path()).expect("absolute workspace path");
    let libs = project.path().join("lib");
    fs::create_dir(&libs)?;
    fs::create_dir(project.path().join("src"))?;
    let device_path = libs.join("device.bx");
    let config_path = libs.join("config.x");
    let device = Url::from_file_path(&device_path).expect("absolute import path");
    let config = Url::from_file_path(&config_path).expect("absolute import path");
    let root = workspace.join("src/circuit.bx")?;
    let source = r#"use device::stage;
use config::Word;
pub block circuit(clk, x: Word) -> u8 { let y = stage(x); y }"#;
    fs::write(project.path().join("src/circuit.bx"), source)?;
    fs::write(&config_path, "pub type Word = u8;")?;
    let mut editor = Editor::start(&workspace, json!({ "importPaths": ["lib"] }), true)?;
    let registration = editor.watcher_registration()?;
    editor.send(Response::new_ok(registration.id, ()).into())?;
    editor.open(&root, 1, source)?;
    let missing = editor.diagnostics(&root)?;
    assert_eq!(missing.version, Some(1));
    assert!(
        missing
            .diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::ERROR)),
        "{missing:?}"
    );

    let stage = "pub block stage(clk, x: u8) -> u8 { reg q: u8; q := x; q }";
    fs::write(&device_path, stage)?;
    editor.watched_file(&device, FileChangeType::CREATED)?;
    let complete = editor.diagnostics(&root)?;
    assert_eq!(complete.version, Some(1));
    assert!(complete.diagnostics.is_empty(), "{complete:?}");

    fs::write(&config_path, "pub type Word = u16;")?;
    editor.watched_file(&config, FileChangeType::CHANGED)?;
    let incompatible = editor.diagnostics(&root)?;
    assert_eq!(incompatible.version, Some(1));
    assert!(
        incompatible
            .diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::ERROR)),
        "{incompatible:?}"
    );
    assert_ne!(incompatible.diagnostics, missing.diagnostics);

    fs::write(&config_path, "pub type Word = u8;")?;
    editor.notify(
        "textDocument/didSave",
        json!({ "textDocument": { "uri": root } }),
    )?;
    assert_eq!(editor.diagnostics(&root)?, complete);

    fs::remove_file(&device_path)?;
    editor.watched_file(&device, FileChangeType::DELETED)?;
    assert_eq!(editor.diagnostics(&root)?, missing);
    #[cfg(unix)]
    {
        // Opening an unsaved buffer through a directory symlink satisfies an
        // import that previously probed the same missing file via its real
        // path.
        std::os::unix::fs::symlink(&libs, project.path().join("alias"))?;
        let alias = workspace.join("alias/device.bx")?;
        editor.open(&alias, 1, stage)?;
        assert_eq!(editor.diagnostics(&root)?, complete);
        editor.close(&alias)?;
        assert_eq!(editor.diagnostics(&root)?, missing);
    }
    editor.shutdown()
}

#[test]
fn watcher_registration_can_complete_during_shutdown() -> TestResult {
    let project = tempdir()?;
    let workspace = Url::from_directory_path(project.path()).expect("absolute workspace path");
    let mut editor = Editor::start(&workspace, json!({}), true)?;
    let registration = editor.watcher_registration()?;
    editor.request(2, "shutdown", Value::Null)?;
    editor.send(Response::new_ok(registration.id, ()).into())?;
    editor.exit()
}

#[test]
fn checking_an_open_library_and_its_importer_publishes_each_diagnostic_once() -> TestResult {
    let project = tempdir()?;
    let library_path = project.path().join("shared.bx");
    let library = Url::from_file_path(&library_path).expect("absolute library path");
    let root = Url::from_file_path(project.path().join("root.bx")).expect("absolute root path");
    let workspace = Url::from_directory_path(project.path()).expect("absolute workspace path");
    let function = "pub fn f() -> u8 { true }";
    fs::write(&library_path, function)?;
    let mut editor = Editor::start(&workspace, json!({}), false)?;

    editor.open(&root, 1, "use shared;")?;
    let disk = editor.diagnostics(&library)?;
    assert_eq!(disk.diagnostics.len(), 1);
    editor.open(&library, 1, function)?;
    let opened = editor.diagnostics(&library)?;
    assert_eq!(opened.version, Some(1));
    assert_eq!(opened.diagnostics, disk.diagnostics);

    editor.change(&library, 2, "pub fn f() -> u8 { typo }")?;
    let unknown_name = editor.diagnostics(&library)?;
    let [diagnostic] = unknown_name.diagnostics.as_slice() else {
        panic!("expected the diagnostic from checking the library itself: {unknown_name:?}");
    };
    assert_eq!(
        diagnostic.range,
        Range::new(Position::new(0, 19), Position::new(0, 23))
    );

    for (version, source, severity) in [
        (
            3,
            "pub block leaf(x:u8) -> u8 { x }",
            DiagnosticSeverity::WARNING,
        ),
        (4, "const_assert!(false);", DiagnosticSeverity::ERROR),
    ] {
        editor.change(&library, version, source)?;
        let report = editor.diagnostics(&library)?;
        assert_eq!(report.version, Some(version));
        let [diagnostic] = report.diagnostics.as_slice() else {
            panic!("{report:?}")
        };
        assert_eq!(diagnostic.severity, Some(severity));
    }
    editor.shutdown()
}

/// Address a particular occurrence using LSP UTF-16 columns.
fn cursor(uri: &Url, source: &str, needle: &str) -> Value {
    let (before, _) = source.split_once(needle).expect("test occurrence");
    let line = before.matches('\n').count();
    let column = before.rsplit('\n').next().unwrap().encode_utf16().count();
    json!({"textDocument":{"uri":uri},"position":{"line":line,"character":column}})
}

#[test]
fn imported_docs_follow_the_receiver_and_unsaved_edits() -> TestResult {
    let root = tempdir()?;
    let folder = Url::from_directory_path(root.path()).unwrap();
    fs::create_dir(root.path().join("lib"))?;
    let lib = folder.join("lib/bus.bx")?;
    let caller = folder.join("reader.bx")?;
    let library = r#"//! Module notes.
/// A **packet**.
#[derive(ToBits)]
pub struct Packet {
  /// A sample is present.
  ///
  /// Read once.
  valid: bool,
}
/// Pass through a packet.
pub fn pass(p: Packet) -> Packet { p }
"#;
    fs::write(root.path().join("lib/bus.bx"), library)?;
    let source = r#"use bus::{Packet, pass};
struct Status {
  // Queue state.
  valid: bool,
}
fn read(p: Packet, s: Status) -> bool {
  let q = pass(p);
  q.valid && s.valid
}
"#;
    let mut editor = Editor::start(&folder, json!({"importPaths":["lib"]}), false)?;
    editor.open(&caller, 1, source)?;
    let at = cursor(&caller, source, "valid &&");
    let definition = editor
        .request(3, "textDocument/definition", at.clone())?
        .result
        .unwrap();
    assert_eq!(
        definition,
        json!({"uri":lib,"range":Range::new(Position::new(7,2),Position::new(7,7))})
    );
    let ty = editor
        .request(
            4,
            "textDocument/typeDefinition",
            cursor(&caller, source, "q.valid"),
        )?
        .result
        .unwrap();
    assert_eq!(ty["uri"], json!(lib));
    assert_eq!(ty["range"]["start"], json!(Position::new(3, 11)));
    for (needle, expected) in [
        (
            "Packet, pass",
            "```bx\npub struct Packet\n```\n\nA **packet**.",
        ),
        (
            "pass(p)",
            "```bx\npub fn pass(p: Packet) -> Packet\n```\n\nPass through a packet.",
        ),
        (
            "valid &&",
            "```bx\nvalid: bool\n```\n\nA sample is present.\n\nRead once.",
        ),
        ("valid\n}", "```bx\nvalid: bool\n```\n\nQueue state."),
    ] {
        let hover = editor
            .request(5, "textDocument/hover", cursor(&caller, source, needle))?
            .result
            .unwrap();
        assert_eq!(
            hover["contents"],
            json!({"kind":"markdown","value":expected}),
            "{needle}"
        );
    }
    editor.open(&lib, 1, library)?;
    editor.change(
        &lib,
        2,
        &library.replace("A sample is present.", "New description."),
    )?;
    let hover = editor
        .request(6, "textDocument/hover", at.clone())?
        .result
        .unwrap();
    assert_eq!(
        hover["contents"]["value"],
        "```bx\nvalid: bool\n```\n\nNew description.\n\nRead once."
    );
    editor.close(&lib)?;
    let hover = editor.request(7, "textDocument/hover", at)?.result.unwrap();
    assert_eq!(
        hover["contents"]["value"],
        "```bx\nvalid: bool\n```\n\nA sample is present.\n\nRead once."
    );
    let symbols = editor
        .request(
            8,
            "textDocument/documentSymbol",
            json!({"textDocument":{"uri":caller}}),
        )?
        .result
        .unwrap();
    assert_eq!(symbols[0]["name"], "Status");
    assert_eq!(symbols[0]["children"][0]["name"], "valid");
    assert_eq!(symbols[1]["name"], "read");
    editor.shutdown()
}

#[test]
fn references_resolve_across_files_and_respect_shadowing() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("sample_ops.bx")?;
    let caller = folder.join("caller.bx")?;
    let source = "/// Detached.\n\npub fn echo(x:u8) -> u8 { let x = x + u8:1; x }";
    fs::write(
        dir.path().join("caller.bx"),
        "use sample_ops; fn read(y:u8) -> u8 { sample_ops::echo(y) }",
    )?;
    fs::write(
        dir.path().join("other.bx"),
        "fn echo(x:u8) -> u8 { x } // echo",
    )?;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, source)?;
    let hover = editor
        .request(3, "textDocument/hover", cursor(&library, source, "echo"))?
        .result
        .unwrap();
    assert_eq!(
        hover["contents"]["value"],
        "```bx\npub fn echo(x:u8) -> u8\n```"
    );
    for (word, decl) in [("x +", "x:u8"), ("x }", "x =")] {
        let def = editor
            .request(4, "textDocument/definition", cursor(&library, source, word))?
            .result
            .unwrap();
        assert_eq!(
            def["range"]["start"],
            cursor(&library, source, decl)["position"]
        );
    }
    let mut params = cursor(&library, source, "echo");
    params["context"] = json!({"includeDeclaration":false});
    let refs = editor
        .request(5, "textDocument/references", params.clone())?
        .result
        .unwrap();
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["uri"], json!(caller));
    params["context"]["includeDeclaration"] = json!(true);
    let refs = editor
        .request(6, "textDocument/references", params)?
        .result
        .unwrap();
    assert_eq!(refs.as_array().unwrap().len(), 2);
    editor.shutdown()
}

#[test]
fn hover_ranges_are_utf16_and_exclude_comments() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("stage.bx")?;
    let source = "block stage(clk,x:u8)->u8{ /* 😀 x */ x }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    let hover = editor
        .request(3, "textDocument/hover", cursor(&uri, source, "x }"))?
        .result
        .unwrap();
    assert_eq!(
        hover["range"]["start"],
        cursor(&uri, source, "x }")["position"]
    );
    assert_eq!(hover["contents"]["value"], "```bx\nx:u8\n```");
    let comment = editor.request(4, "textDocument/hover", cursor(&uri, source, "x */"))?;
    assert!(comment.result.is_none_or(|v| v.is_null()));
    editor.shutdown()
}

#[test]
fn dslx_import_precedes_bx_for_register_and_literal_fields() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("stage.bx")?;
    let library = folder.join("wire.x")?;
    fs::write(
        dir.path().join("wire.x"),
        "pub struct Packet {\n  /// From DSLX.\n  valid: bool,\n}",
    )?;
    fs::write(
        dir.path().join("wire.bx"),
        "pub struct Packet { valid: bool, }",
    )?;
    let source = r#"use wire::Packet;
block stage(clk, x: bool) -> bool {
    reg p: Packet;
    p := Packet { valid: x };
    p.valid
}
"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    for needle in ["valid: x", "valid\n}"] {
        let at = cursor(&uri, source, needle);
        let target = editor
            .request(3, "textDocument/definition", at.clone())?
            .result
            .unwrap();
        assert_eq!(target["uri"], json!(library));
        assert_eq!(target["range"]["start"], json!(Position::new(2, 2)));
        let hover = editor.request(4, "textDocument/hover", at)?.result.unwrap();
        assert_eq!(
            hover["contents"]["value"],
            "```bx\nvalid: bool\n```\n\nFrom DSLX."
        );
    }
    editor.shutdown()
}
