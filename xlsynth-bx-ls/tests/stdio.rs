// SPDX-License-Identifier: Apache-2.0

//! Drive the BX language server as an editor would, including unsaved buffers
//! and changes to the workspace between requests.

use std::error::Error;
use std::fs;
use std::io::{self, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use lsp_server::{Message, Notification, Request, Response};
use lsp_types::{
    DiagnosticSeverity, DocumentSymbol, FileChangeType, Position, PublishDiagnosticsParams, Range,
    SymbolKind, Url,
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
        Self::start_with_workspace_capabilities(
            workspace,
            options,
            json!({
                "didChangeWatchedFiles": { "dynamicRegistration": watch_files }
            }),
        )
    }

    fn start_with_workspace_capabilities(
        workspace: &Url,
        options: Value,
        capabilities: Value,
    ) -> TestResult<Self> {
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
                    "workspace": capabilities
                },
                "initializationOptions": options
            }),
        )?;
        let capabilities = &init.result.ok_or("missing initialize result")?["capabilities"];
        for provider in [
            "definitionProvider",
            "typeDefinitionProvider",
            "implementationProvider",
            "hoverProvider",
            "referencesProvider",
            "documentHighlightProvider",
            "documentSymbolProvider",
            "foldingRangeProvider",
            "inlayHintProvider",
            "selectionRangeProvider",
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

    /// Acknowledge a refresh before requesting hints for an unchanged buffer.
    fn hint_refresh(&mut self) -> TestResult {
        let refresh = self.receive(|message| match message {
            Message::Request(request) => Some(request),
            _ => None,
        })?;
        assert_eq!(refresh.method, "workspace/inlayHint/refresh");
        self.send(Response::new_ok(refresh.id, ()).into())?;
        Ok(())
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

    /// Requests are synchronous. IDs 1 and 2 belong to initialize and shutdown.
    fn query(&mut self, method: &str, params: Value) -> TestResult<Value> {
        let reply = self.request(3, &format!("textDocument/{method}"), params)?;
        Ok(reply.result.unwrap_or(Value::Null))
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

#[cfg(unix)]
#[test]
fn shutdown_does_not_wait_for_active_or_queued_reference_searches() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("api.bx")?;
    let source = "pub fn sample() -> u8 { u8:1 }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;

    // Only the workspace search reads this unopened file. Hold its import
    // open so the worker cannot finish before the client asks to shut down.
    let pipe = dir.path().join("slow.bx");
    assert!(Command::new("mkfifo").arg(&pipe).status()?.success());
    fs::write(dir.path().join("caller.bx"), "use slow::sample;")?;
    let mut params = cursor(&uri, source, "sample");
    params["context"] = json!({"includeDeclaration":false});
    let query = |id: i32| Request::new(id.into(), "textDocument/references".into(), params.clone());
    editor.send(query(3).into())?;
    let (opened_tx, opened_rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = opened_tx.send(fs::OpenOptions::new().write(true).open(pipe));
    });
    let _writer = opened_rx.recv_timeout(TIMEOUT)??;
    editor.send(query(4).into())?;
    editor.shutdown()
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
fn navigation_tracks_imported_type_parameters_without_editing_the_caller() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("bus.bx")?;
    let caller = folder.join("reader.bx")?;
    let by_width = "pub struct Packet<N: u32> { data: uN[N] }";
    let by_type = "pub struct Packet<T> { data: T }";
    let source = "use bus::Packet; fn read(p: Packet<(u8, u8)>) -> (u8, u8) { p.data }";
    let field = cursor(&caller, source, "data");
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, by_width)?;
    editor.open(&caller, 1, source)?;
    let broken = editor.diagnostics(&caller)?;
    assert_eq!(broken.diagnostics.len(), 1);
    assert!(editor.query("definition", field.clone())?.is_null());

    // Only the imported signature tells the parser to read the tuple as a
    // type. Both foreground navigation and the references worker need it.
    editor.change(&library, 2, by_type)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let definition = editor.query("definition", field.clone())?;
    let mut declaration = cursor(&library, by_type, "data");
    assert_eq!(definition["uri"], json!(library));
    assert_eq!(definition["range"]["start"], declaration["position"]);
    declaration["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", declaration)?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["uri"], json!(caller));
    assert_eq!(refs[0]["range"]["start"], field["position"]);

    editor.change(&library, 3, by_width)?;
    assert_eq!(editor.diagnostics(&caller)?, broken);
    assert!(editor.query("definition", field)?.is_null());
    editor.shutdown()
}

#[test]
fn destructured_bindings_distinguish_imported_and_local_packets() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("bus.bx")?;
    let caller = folder.join("reader.bx")?;
    let bus = r#"pub struct Packet {
    /// A transfer is ready.
    valid: bool,
}"#;
    let source = r#"use bus as b;
struct Packet { valid: bool }
fn read(p: b::Packet, local: Packet) -> bool {
    let (q, r) = (p, local);
    q.valid && r.valid
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, bus)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let at = |needle| cursor(&caller, source, needle);
    let decl = |needle| cursor(&library, bus, needle);
    let binding = editor.query("definition", at("q.valid"))?;
    assert_eq!(binding["uri"], json!(caller));
    assert_eq!(binding["range"]["start"], at("q, r")["position"]);
    let ty = editor.query("typeDefinition", at("q.valid"))?;
    assert_eq!(ty["uri"], json!(library));
    assert_eq!(ty["range"]["start"], decl("Packet")["position"]);
    let field = editor.query("definition", at("valid &&"))?;
    assert_eq!(field["uri"], json!(library));
    assert_eq!(field["range"]["start"], decl("valid:")["position"]);
    let hover = editor.query("hover", at("valid &&"))?;
    assert_eq!(
        hover["contents"]["value"],
        "```bx\nvalid: bool\n```\n\nA transfer is ready."
    );
    let mut params = decl("valid:");
    params["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", params.clone())?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["uri"], json!(caller));
    assert_eq!(refs[0]["range"]["start"], at("valid &&")["position"]);

    // Swap the inferred types without moving either field use.
    editor.change(&caller, 2, &source.replace("(p, local)", "(local, p)"))?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let local = editor.query("definition", at("valid &&"))?;
    assert_eq!(local["uri"], json!(caller));
    assert_eq!(local["range"]["start"], at("valid:")["position"]);
    let refs = editor.query("references", params)?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["range"]["start"], at("valid\n")["position"]);
    editor.shutdown()
}

#[test]
fn checked_parameters_and_lets_navigate_to_the_same_specialized_type() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("reader.bx")?;
    let source = r#"struct Packet { valid: bool }
fn ready<T>(p: T) -> bool { let q = p; p.valid && q.valid }
fn read(pkt: Packet) -> bool { ready(pkt) }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let at = |needle| cursor(&uri, source, needle);
    let mut declaration = at("valid:");
    declaration["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", declaration)?;
    assert_eq!(refs.as_array().unwrap().len(), 2);
    for (i, receiver, binding, field) in [
        (0, "p.valid", "p: T", "valid &&"),
        (1, "q.valid", "q =", "valid }"),
    ] {
        let def = editor.query("definition", at(receiver))?;
        assert_eq!(def["range"]["start"], at(binding)["position"]);
        let ty = editor.query("typeDefinition", at(receiver))?;
        assert_eq!(ty["range"]["start"], at("Packet {")["position"]);
        let def = editor.query("definition", at(field))?;
        assert_eq!(def["range"]["start"], at("valid:")["position"]);
        let hover = editor.query("hover", at(field))?;
        assert_eq!(hover["contents"]["value"], "```bx\nvalid: bool\n```");
        assert_eq!(refs[i]["range"]["start"], at(field)["position"]);
    }
    editor.shutdown()
}

#[test]
fn checked_field_selectors_follow_specialized_and_computed_receivers() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("bus.bx")?;
    let caller = folder.join("reader.bx")?;
    let bus = r#"pub struct Packet {
    /// Ready to transfer.
    valid: bool,
}
pub struct Wrap<T> { item: T }"#;
    let source = r#"use bus::{Packet, Wrap};
struct Other { valid: bool }
fn id<T>(x: T) -> T { x }
fn read(w: Wrap<Packet>, xs: Packet[2], p: Packet, o: Other, valid: bool) -> bool {
    w.item.valid && xs[0].valid && id(p).valid && id(o).valid && valid
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, bus)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let at = |needle| cursor(&caller, source, needle);
    let range = |line, start, end| Range::new(Position::new(line, start), Position::new(line, end));
    assert_eq!(
        editor.query("definition", at("item."))?,
        json!({"uri":library, "range":range(4, 21, 25)})
    );
    assert_eq!(
        editor.query("typeDefinition", at("item."))?,
        json!({"uri":library, "range":range(0, 11, 17)})
    );

    let sites = [
        ("valid && xs", range(4, 11, 16)),
        ("valid && id(p)", range(4, 26, 31)),
        ("valid && id(o)", range(4, 41, 46)),
    ];
    for (needle, site) in sites {
        assert_eq!(
            editor.query("definition", at(needle))?,
            json!({"uri":library, "range":range(2, 4, 9)}),
            "{needle}"
        );
        assert_eq!(
            editor.query("hover", at(needle))?,
            json!({
                "contents":{"kind":"markdown","value":"```bx\nvalid: bool\n```\n\nReady to transfer."},
                "range":site
            }),
            "{needle}"
        );
    }
    // Neither Other.valid nor the parameter named valid belongs to Packet.
    assert_eq!(
        editor.query("definition", at("valid && valid"))?,
        json!({"uri":caller, "range":range(1, 15, 20)})
    );
    let refs = sites.map(|(_, site)| json!({"uri":caller,"range":site}));
    for mut query in [cursor(&library, bus, "valid:"), at("valid && id(p)")] {
        query["context"] = json!({"includeDeclaration":false});
        assert_eq!(editor.query("references", query)?, json!(refs));
    }

    // An unfinished edit preserves lexical bindings but not the previous
    // check's resolution of selectors at identical offsets.
    editor.change(&caller, 2, &format!("{source}\nfn unfinished("))?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics.len(), 1);
    assert!(editor.query("definition", at("valid && xs"))?.is_null());
    assert!(editor.query("typeDefinition", at("item."))?.is_null());
    assert_eq!(
        editor.query("definition", at("w.item"))?["range"]["start"],
        at("w: Wrap")["position"]
    );
    editor.shutdown()
}

#[test]
fn ambiguous_members_can_still_have_a_known_result_type() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("fields.bx")?;
    let source = r#"struct Leaf { flag: bool }
struct A { item: Leaf }
struct B { item: Leaf }
impl A { fn leaf(self) -> Leaf { self.item } }
impl B { fn leaf(self) -> Leaf { self.item } }
struct Wrap<T> { data: T }
fn read<T>(w: Wrap<T>) -> bool { w.data.item.flag && w.data.leaf().flag }
fn both(a: Wrap<A>, b: Wrap<B>) -> bool { read(a) && read(b) }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let at = |needle| cursor(&uri, source, needle);
    for (method, token, expected) in [
        ("definition", "data.", "data:"),
        ("typeDefinition", "item.", "Leaf {"),
        ("typeDefinition", "leaf()", "Leaf {"),
        ("definition", "flag &&", "flag:"),
        ("definition", "flag }", "flag:"),
    ] {
        let result = editor.query(method, at(token))?;
        assert_eq!(result["range"]["start"], at(expected)["position"]);
    }
    assert!(editor.query("typeDefinition", at("data."))?.is_null());
    for member in ["item.", "leaf()"] {
        assert!(editor.query("definition", at(member))?.is_null());
        assert!(editor.query("hover", at(member))?.is_null());
    }
    editor.shutdown()
}

#[test]
fn checked_binding_navigation_requires_the_same_import_snapshot() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let path = dir.path().join("bus.bx");
    let library = folder.join("bus.bx")?;
    let caller = folder.join("reader.bx")?;
    let packet = "pub struct Packet<T> { data: T }";
    let other = "pub struct Other { data: bool }";
    let bus = format!("{packet}\n{other}");
    fs::write(&path, &bus)?;
    let modified = fs::metadata(&path)?.modified()?;
    let source = r#"use bus::Packet;
fn id<T>(x: T) -> T { x }
fn read(p: Packet<bool>) -> bool {
    let q = id(p);
    let copy = p;
    q.data && copy.data && id(p).data
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let at = |needle| cursor(&caller, source, needle);
    let ty = editor.query("typeDefinition", at("q.data"))?;
    assert_eq!(ty["uri"], json!(library));
    let selector = at("data\n");
    assert_eq!(
        editor.query("definition", selector.clone())?["range"]["start"],
        cursor(&library, &bus, "data: T")["position"]
    );
    assert_eq!(
        ty["range"]["start"],
        cursor(&library, &bus, "Packet")["position"]
    );

    // Packet's token now names Other despite identical size and mtime.
    // The annotation is still navigable via copy, but id returns T.
    let changed = format!("{other}\n{packet}");
    fs::write(&path, &changed)?;
    fs::File::options()
        .write(true)
        .open(&path)?
        .set_modified(modified)?;
    assert!(editor.query("typeDefinition", at("q.data"))?.is_null());
    assert!(editor.query("definition", selector.clone())?.is_null());
    let syntax = editor.query("typeDefinition", at("copy.data"))?;
    assert_eq!(
        syntax["range"]["start"],
        cursor(&library, &changed, "Packet")["position"]
    );

    editor.watched_file(&library, FileChangeType::CHANGED)?;
    assert_eq!(editor.query("typeDefinition", at("q.data"))?, syntax);
    assert_eq!(
        editor.query("definition", selector)?["range"]["start"],
        cursor(&library, &changed, "data: T")["position"]
    );

    // A failed check must drop the previous types, not the source index.
    editor.change(&caller, 2, &format!("{source}\nfn bad() -> u8 {{ true }}"))?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics.len(), 1);
    assert!(editor.query("typeDefinition", at("q.data"))?.is_null());
    assert_eq!(editor.query("typeDefinition", at("copy.data"))?, syntax);
    editor.shutdown()
}

#[test]
fn checked_lets_follow_the_callers_transitive_imports() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let types = "pub struct A { valid: bool } pub struct Other { valid: bool }";
    let facade = r#"use wire;
pub type Frame = wire::A;
pub fn ready(p: Frame) -> bool { let (item, _) = (p, false); item.valid }"#;
    let caller = folder.join("caller.bx")?;
    let source = r#"use facade;
fn read(p: facade::Frame) -> bool { let q = p; q.valid && facade::ready(p) }"#;
    fs::write(dir.path().join("wire.bx"), types)?;
    fs::write(dir.path().join("facade.bx"), facade)?;
    fs::create_dir(dir.path().join("lib"))?;
    let mut editor = Editor::start(&folder, json!({"importPaths":["lib"]}), false)?;
    let wire = folder.join("wire.bx")?;
    editor.open(&wire, 1, types)?;
    assert_eq!(editor.diagnostics(&wire)?.diagnostics, []);
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let mut field = cursor(&caller, source, "valid");
    field["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", field)?;
    assert_eq!(refs.as_array().unwrap().len(), 2);
    assert_eq!(refs[1]["uri"], json!(folder.join("facade.bx")?));
    let mut declaration = cursor(&wire, types, "valid");
    declaration["context"] = json!({"includeDeclaration":false});
    assert_eq!(editor.query("references", declaration)?, refs);

    // Only the intermediate alias changes, not either endpoint of the
    // checked type link. Navigation must still agree with the annotation.
    fs::write(
        dir.path().join("facade.bx"),
        facade.replace("wire::A", "wire::Other"),
    )?;
    let ty = editor.query("typeDefinition", cursor(&caller, source, "q.valid"))?;
    assert_eq!(ty["uri"], json!(wire));
    assert_eq!(
        ty["range"]["start"],
        cursor(&wire, types, "Other {")["position"]
    );

    // Even after a recheck, a higher-priority candidate can appear.
    editor.watched_file(&folder.join("facade.bx")?, FileChangeType::CHANGED)?;
    assert_eq!(
        editor.query("typeDefinition", cursor(&caller, source, "q.valid"))?,
        ty
    );
    fs::write(dir.path().join("lib/wire.bx"), types)?;
    let ty = editor.query("typeDefinition", cursor(&caller, source, "q.valid"))?;
    assert_eq!(ty["uri"], json!(folder.join("lib/wire.bx")?));
    editor.shutdown()
}

#[test]
fn field_references_use_the_callers_specialization_of_an_open_library() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let caller = folder.join("caller.bx")?;
    let library = folder.join("facade.bx")?;
    let wire = folder.join("wire.bx")?;
    let packet = "pub struct Packet { valid: bool }";
    let facade = "pub fn ready<T>(p: T) -> bool { let (q, _) = (p, false); q.valid }";
    let source = r#"use facade;
use wire::Packet;
fn read(p: Packet) -> bool { p.valid && facade::ready(p) }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&wire, 1, packet)?;
    editor.open(&library, 1, facade)?;
    assert_eq!(editor.diagnostics(&library)?.diagnostics, []);
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);

    // Only the caller instantiates ready<Packet>.
    let mut at = cursor(&caller, source, "valid");
    at["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", at.clone())?;
    assert_eq!(refs.as_array().unwrap().len(), 2);
    assert_eq!(refs[1]["uri"], json!(library));
    assert_eq!(
        refs[1]["range"]["start"],
        cursor(&library, facade, "valid")["position"]
    );
    let mut declaration = cursor(&wire, packet, "valid:");
    declaration["context"] = json!({"includeDeclaration":false});
    assert_eq!(editor.query("references", declaration.clone())?, refs);

    // Two open callers contribute the same q.valid occurrence, not two
    // references or an ambiguity that hides the occurrence entirely.
    let second = folder.join("second.bx")?;
    editor.open(&second, 1, source)?;
    assert_eq!(editor.diagnostics(&second)?.diagnostics, []);
    let both = editor.query("references", declaration.clone())?;
    assert_eq!(editor.query("references", at)?, both);
    assert_eq!(both.as_array().unwrap().len(), 3);
    assert_eq!(both[0], refs[0]);
    assert_eq!(both[1], refs[1]);
    assert_eq!(both[2]["uri"], json!(second));
    assert_eq!(both[2]["range"], refs[0]["range"]);
    editor.close(&second)?;

    // A failed importer retains syntax but must not hide the library's
    // independently checked binding.
    let concrete =
        "use wire::Packet; pub fn ready(p: Packet) -> bool { let (q, _) = (p, false); q.valid }";
    editor.change(&library, 2, concrete)?;
    assert_eq!(editor.diagnostics(&library)?.diagnostics, []);
    editor.change(&caller, 2, &format!("{source}\nfn bad() -> u8 {{ true }}"))?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics.len(), 1);
    let refs = editor.query("references", declaration)?;
    assert_eq!(refs.as_array().unwrap().len(), 2);
    assert_eq!(refs[1]["uri"], json!(library));
    editor.shutdown()
}

#[test]
fn field_references_distinguish_specializations_of_the_same_generic_body() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let wire = folder.join("wire.bx")?;
    let library = folder.join("facade.bx")?;
    let types = r#"pub struct Packet { valid: bool }
pub struct Other { valid: bool, data: u8 }"#;
    let facade = r#"fn id<T>(x: T) -> T { x }
pub fn ready<T>(p: T) -> bool {
    let (q, _) = (p, false);
    p.valid && q.valid && id(p).valid
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&wire, 1, types)?;
    editor.open(&library, 1, facade)?;
    let mut sites = Vec::new();
    for (ty, field) in [("Packet", "valid: bool }"), ("Other", "valid: bool,")] {
        let caller = folder.join(&format!("caller_{ty}.bx"))?;
        let source = format!(
            "use facade; use wire::{ty}; fn read(p: {ty}) -> bool {{ p.valid && facade::ready(p) }}"
        );
        editor.open(&caller, 1, &source)?;
        assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
        sites.push((
            cursor(&caller, &source, "valid"),
            cursor(&wire, types, field),
        ));
    }

    // Both checks see both field declarations, but only one concrete use
    // belongs to each. The generic body belongs to both. Unlike p and q,
    // id(p) has no binding whose type could resolve the selector.
    for (mut at, mut declaration) in sites {
        at["context"] = json!({"includeDeclaration":false});
        declaration["context"] = at["context"].clone();
        let refs = editor.query("references", declaration)?;
        assert_eq!(editor.query("references", at.clone())?, refs);
        assert_eq!(refs.as_array().unwrap().len(), 4);
        assert_eq!(refs[0]["uri"], at["textDocument"]["uri"]);
        assert_eq!(refs[0]["range"]["start"], at["position"]);
        for (i, field) in [(1, "valid && q"), (2, "valid && id"), (3, "valid\n")] {
            assert_eq!(refs[i]["uri"], json!(library));
            assert_eq!(
                refs[i]["range"]["start"],
                cursor(&library, facade, field)["position"]
            );
        }
    }
    editor.shutdown()
}

#[test]
fn method_references_distinguish_callers_of_the_same_generic_body() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("facade.bx")?;
    let facade = r#"fn id<T>(x: T) -> T { x }
pub fn dup<T>(p: T) -> T { id(p).copy() }"#;
    let source = r#"use facade;
pub struct Packet { valid: bool }
impl Packet { pub fn copy(self) -> Self { self } }
fn read(p: Packet) -> (Packet, Packet) { (p.copy(), facade::dup(p)) }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, facade)?;
    let callers = [folder.join("caller_a.bx")?, folder.join("caller_b.bx")?];
    for caller in &callers {
        editor.open(caller, 1, source)?;
        assert_eq!(editor.diagnostics(caller)?.diagnostics, []);
    }

    // Even the declaration tokens are identical in the two roots. Only
    // the call in the generic body belongs to both sets of references.
    for caller in &callers {
        let at = |needle| cursor(caller, source, needle);
        for mut query in [at("copy(self)"), at("copy()")] {
            query["context"] = json!({"includeDeclaration":false});
            let refs = editor.query("references", query)?;
            assert_eq!(refs.as_array().unwrap().len(), 2);
            assert_eq!(refs[0]["uri"], json!(caller));
            assert_eq!(refs[0]["range"]["start"], at("copy()")["position"]);
            assert_eq!(refs[1]["uri"], json!(library));
            assert_eq!(
                refs[1]["range"]["start"],
                cursor(&library, facade, "copy()")["position"]
            );
        }
    }
    editor.shutdown()
}

#[test]
fn member_references_find_specializations_in_the_declaring_file() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let caller = folder.join("caller.bx")?;
    let library = folder.join("facade.bx")?;
    let facade = r#"pub struct Packet { valid: bool }
impl Packet { fn ok(self) -> bool { true } }
pub fn ready<T>(p: T) -> bool { let (q, _) = (p, false); q.ok() && q.valid }"#;
    let source = "use facade; fn read(p: facade::Packet) -> bool { p.valid && facade::ready(p) }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, facade)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let mut at = cursor(&caller, source, "valid");
    let mut declaration = cursor(&library, facade, "valid:");
    for include in [false, true] {
        at["context"] = json!({"includeDeclaration":include});
        declaration["context"] = at["context"].clone();
        let refs = editor.query("references", declaration.clone())?;
        assert_eq!(editor.query("references", at.clone())?, refs);
        let refs = refs.as_array().unwrap();
        assert_eq!(refs.len(), 2 + usize::from(include));
        assert_eq!(refs[0]["uri"], json!(caller));
        if include {
            assert_eq!(refs[1]["uri"], json!(library));
            assert_eq!(refs[1]["range"]["start"], declaration["position"]);
        }
        let body = refs.last().unwrap();
        assert_eq!(body["uri"], json!(library));
        assert_eq!(
            body["range"]["start"],
            cursor(&library, facade, "valid }")["position"]
        );
    }
    // The method is private, but its caller's specialization is still
    // needed to identify the receiver inside this file.
    let mut method = cursor(&library, facade, "ok(self)");
    method["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", method)?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["uri"], json!(library));
    assert_eq!(
        refs[0]["range"]["start"],
        cursor(&library, facade, "ok()")["position"]
    );
    editor.shutdown()
}

#[cfg(unix)]
#[test]
fn field_references_match_unopened_imports_through_directory_symlinks() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    fs::create_dir(dir.path().join("src"))?;
    std::os::unix::fs::symlink("src", dir.path().join("alias"))?;
    let library = folder.join("src/facade.bx")?;
    let facade = "pub fn ready<T>(p: T) -> bool { let (q, _) = (p, false); q.valid }";
    fs::write(dir.path().join("src/facade.bx"), facade)?;
    fs::write(
        dir.path().join("src/wire.bx"),
        "pub struct Packet { valid: bool }",
    )?;

    // The reader and the workspace walk use src/. Only the caller that
    // imports through alias/ knows that q is a Packet.
    let reader = folder.join("reader.bx")?;
    let caller = folder.join("caller.bx")?;
    let source = "use src::wire::Packet; fn read(p: Packet) -> bool { p.valid }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&reader, 1, source)?;
    editor.open(
        &caller,
        1,
        "use alias::facade; use alias::wire::Packet; fn ok(p: Packet) -> bool { facade::ready(p) }",
    )?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let mut at = cursor(&reader, source, "valid");
    at["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", at)?;
    assert_eq!(refs.as_array().unwrap().len(), 2);
    assert_eq!(refs[0]["uri"], json!(reader));
    assert_eq!(refs[1]["uri"], json!(library));
    assert_eq!(
        refs[1]["range"]["start"],
        cursor(&library, facade, "valid")["position"]
    );

    // The checked type of p uses the first spelling (src/), but the
    // constructor label follows the written a::Packet through alias/.
    // Both selections must find q.valid in the same generic body.
    let facade = format!("pub struct Packet {{ valid: bool }}\n{facade}");
    fs::write(dir.path().join("src/facade.bx"), &facade)?;
    let alias = folder.join("alias/facade.bx")?;
    let source = r#"use src::facade as f;
use alias::facade as a;
fn read(p: a::Packet) -> bool { p.valid && f::ready(p) }
fn other() -> a::Packet { a::Packet { valid: false } }"#;
    editor.change(&caller, 2, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    for (site, spelling) in [("valid && f", &library), ("valid: false", &alias)] {
        let mut at = cursor(&caller, source, site);
        let def = editor.query("definition", at.clone())?;
        assert_eq!(def["uri"], json!(spelling));
        assert_eq!(
            def["range"]["start"],
            cursor(spelling, &facade, "valid: bool")["position"]
        );
        at["context"] = json!({"includeDeclaration":false});
        let refs = editor.query("references", at)?;
        assert_eq!(refs.as_array().unwrap().len(), 3, "{refs:?}");
        assert_eq!(refs[2]["uri"], json!(spelling));
        assert_eq!(
            refs[2]["range"]["start"],
            cursor(spelling, &facade, "valid }")["position"]
        );
    }
    editor.shutdown()
}

#[cfg(unix)]
#[test]
fn checked_lets_follow_a_retargeted_import_of_an_open_buffer() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let caller = folder.join("caller.bx")?;
    let first = folder.join("first.bx")?;
    let alias = dir.path().join("bus.bx");
    let bus = "pub struct Packet { valid: bool }";
    fs::write(dir.path().join("first.bx"), bus)?;
    fs::write(dir.path().join("second.bx"), bus)?;
    std::os::unix::fs::symlink("first.bx", &alias)?;
    let source = "use bus::Packet; fn read(p: Packet) -> bool { let q = p; q.valid }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&first, 1, bus)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let at = |s| cursor(&caller, source, s);
    let ty = editor.query("typeDefinition", at("q.valid"))?;
    assert_eq!(ty["uri"], json!(first));

    fs::remove_file(&alias)?;
    std::os::unix::fs::symlink("second.bx", &alias)?;
    let current = editor.query("typeDefinition", at("p;"))?;
    assert_eq!(current["uri"], json!(folder.join("bus.bx")?));
    assert_eq!(editor.query("typeDefinition", at("q.valid"))?, current);

    // Conversely, an open symlink can start overriding a disk import
    // without any change to the imported file or its metadata.
    editor.close(&first)?;
    editor.open(
        &folder.join("bus.bx")?,
        1,
        "pub struct Packet { spare: bool, valid: bool }",
    )?;
    let source = "use first::Packet; fn read(p: Packet) -> bool { let q = p; p.valid && q.valid }";
    editor.change(&caller, 2, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let at = |s| cursor(&caller, source, s);
    assert_eq!(
        editor.query("typeDefinition", at("q.valid"))?["uri"],
        json!(first)
    );
    fs::remove_file(&alias)?;
    std::os::unix::fs::symlink("first.bx", &alias)?;
    let current = editor.query("definition", at("valid &&"))?;
    assert_eq!(current["uri"], json!(folder.join("bus.bx")?));
    assert_eq!(editor.query("definition", at("valid }"))?, current);
    editor.shutdown()
}

#[test]
fn a_dslx_constant_can_change_a_checked_bx_type() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let caller = folder.join("read.bx")?;
    let path = dir.path().join("config.x");
    fs::write(&path, "pub const FLAG = true;")?;
    let source = r#"use config::FLAG;
struct A { valid: bool }
struct B { valid: bool }
fn read(a: A, b: B) -> bool {
    let q = const if FLAG { a } else { b };
    q.valid
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let at = |s| cursor(&caller, source, s);
    let ty = editor.query("typeDefinition", at("q.valid"))?;
    assert_eq!(ty["range"]["start"], at("A {")["position"]);
    fs::write(&path, "pub const FLAG = false;")?;
    assert!(editor.query("typeDefinition", at("q.valid"))?.is_null());
    editor.watched_file(&folder.join("config.x")?, FileChangeType::CHANGED)?;
    let ty = editor.query("typeDefinition", at("q.valid"))?;
    assert_eq!(ty["range"]["start"], at("B {")["position"]);
    editor.shutdown()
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
  packet: Packet,
}
fn read(p: Packet, s: Status) -> bool {
  let q = pass(p);
  let nested = current(s).packet;
  q.valid && nested.valid && s.valid
}
fn current(s: Status) -> Status { s }
"#;
    let mut editor = Editor::start(&folder, json!({"importPaths":["lib"]}), false)?;
    editor.open(&caller, 1, source)?;
    let at = |needle| cursor(&caller, source, needle);
    let definition = editor.query("definition", at("valid && nested"))?;
    assert_eq!(editor.query("definition", at("valid && s"))?, definition);
    assert_eq!(definition["uri"], json!(lib));
    assert_eq!(
        definition["range"],
        json!(Range::new(Position::new(7, 2), Position::new(7, 7)))
    );
    let ty = editor.query("typeDefinition", at("q.valid"))?;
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
        let hover = editor.query("hover", at(needle))?;
        assert_eq!(
            hover["contents"],
            json!({"kind":"markdown","value":expected}),
            "{needle}"
        );
    }
    let original = editor.query("hover", at("valid &&"))?;
    editor.open(&lib, 1, library)?;
    editor.change(
        &lib,
        2,
        &library.replace("A sample is present.", "New description."),
    )?;
    let edited = editor.query("hover", at("valid &&"))?;
    assert_eq!(
        edited["contents"]["value"],
        "```bx\nvalid: bool\n```\n\nNew description.\n\nRead once."
    );
    editor.close(&lib)?;
    assert_eq!(editor.query("hover", at("valid &&"))?, original);

    let symbols = editor.query("documentSymbol", json!({"textDocument":{"uri":caller}}))?;
    assert_eq!(symbols[0]["name"], "Status");
    assert_eq!(symbols[0]["children"][0]["name"], "valid");
    assert_eq!(symbols[1]["name"], "read");
    editor.shutdown()
}

#[test]
fn inlay_hints_use_the_utf16_end_of_each_unannotated_binding() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("bindings.bx")?;
    let source = r#"#[allow(combinational_block)] block read(x: u8) -> u8 {
    /* 😀 */ let (byte, _, valid) = (x, x, true);
    let fallback: u8 = x;
    let (data, ready): (u8, bool) = (byte, valid);
    if ready { data } else { fallback }
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let params =
        |start, end| json!({"textDocument": {"uri": uri}, "range": Range::new(start, end)});
    let byte = Position::new(1, 22);
    let valid = Position::new(1, 32);
    let first = json!({"position": byte, "label": ": u8", "kind": 1});
    let second = json!({"position": valid, "label": ": bool", "kind": 1});
    let full = params(Position::default(), Position::new(5, 1));
    assert_eq!(editor.query("inlayHint", full)?, json!([first, second]));
    // Only the insertion point, not the whole name, must be in [start, end).
    assert_eq!(
        editor.query("inlayHint", params(byte, valid))?,
        json!([first])
    );
    assert_eq!(editor.query("inlayHint", params(valid, valid))?, json!([]));
    editor.shutdown()
}

#[test]
fn inlay_hints_interleave_types_and_nested_arguments_in_source_order() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("arguments.bx")?;
    let source = r#"fn keep<N: u32>(_: bool, data: uN[N]) -> uN[N] { let copy = data; copy }
fn combine(left: u8, right: u8, mask: u8) -> u8 { (left + right) & mask }
#[allow(combinational_block)] block read(x: u8, mask: u8) -> u8 {
    let result = combine(
        /* 😀 */ keep<8>(true, x),
        (x + x), mask);
    let byte = result + x;
    byte
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let params =
        |start, end| json!({"textDocument": {"uri": uri}, "range": Range::new(start, end)});
    let outer = Position::new(4, 17);
    let next = Position::new(5, 8);
    // The discard consumes true, and mask already spells its parameter name.
    let expected = json!([
        {"position": Position::new(3, 14), "label": ": u8", "kind": 1},
        {"position": outer, "label": "left:", "kind": 2, "paddingRight": true},
        {"position": Position::new(4, 31), "label": "data:", "kind": 2, "paddingRight": true},
        {"position": next, "label": "right:", "kind": 2, "paddingRight": true},
        {"position": Position::new(6, 12), "label": ": u8", "kind": 1}
    ]);
    let full = params(Position::default(), Position::new(8, 1));
    assert_eq!(editor.query("inlayHint", full)?, expected);
    // The call to combine begins above the viewport, but its first argument
    // begins exactly at the left edge. Its second argument is just outside.
    assert_eq!(
        editor.query("inlayHint", params(outer, next))?,
        json!([expected[1], expected[2]])
    );
    editor.shutdown()
}

#[test]
fn argument_hints_follow_unsaved_method_parameter_renames() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("bus.bx")?;
    let caller = folder.join("reader.bx")?;
    let bus = r#"pub struct Packet { data: u8 }
impl Packet { pub fn plus(self, offset: u8) -> u8 { self.data + offset } }"#;
    let source = r#"use bus::Packet;
fn read(xs: Packet[2]) -> u8 {
    xs[0].plus(u8:2)
}"#;
    let mut editor = Editor::start_with_workspace_capabilities(
        &folder,
        json!({}),
        json!({"inlayHint": {"refreshSupport": true}}),
    )?;
    editor.open(&library, 1, bus)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let params = json!({
        "textDocument": {"uri": caller},
        "range": Range::new(Position::default(), Position::new(3, 1))
    });
    let hints = |label: &str| json!([{"position": Position::new(2, 15), "label": label, "kind": 2, "paddingRight": true}]);
    assert_eq!(editor.query("inlayHint", params.clone())?, hints("offset:"));
    editor.change(&library, 2, &bus.replace("offset", "delta"))?;
    editor.hint_refresh()?;
    assert_eq!(editor.query("inlayHint", params)?, hints("delta:"));
    editor.shutdown()
}

#[test]
fn argument_hints_refresh_after_disk_changes_even_in_a_parsed_prefix() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let caller = folder.join("reader.bx")?;
    let bus = folder.join("bus.bx")?;
    let path = dir.path().join("bus.bx");
    let library = "pub fn get(data: u8) -> u8 { data }";
    fs::write(&path, library)?;
    let mut editor = Editor::start_with_workspace_capabilities(
        &folder,
        json!({}),
        json!({"inlayHint": {"refreshSupport": true}}),
    )?;
    let source = "use bus; fn read(x: u8) -> u8 { bus::get(x) }";
    editor.open(&caller, 1, source)?;
    let params = json!({
        "textDocument": {"uri": caller},
        "range": Range::new(Position::default(), Position::new(1, 0))
    });
    assert_eq!(
        editor.query("inlayHint", params.clone())?[0]["label"],
        "data:"
    );

    // A watcher batch naming the caller is not an edit to its buffer.
    fs::write(&path, library.replace("data", "packet"))?;
    editor.notify(
        "workspace/didChangeWatchedFiles",
        json!({"changes": [
            {"uri": bus, "type": FileChangeType::CHANGED},
            {"uri": caller, "type": FileChangeType::CHANGED}
        ]}),
    )?;
    editor.hint_refresh()?;
    assert_eq!(
        editor.query("inlayHint", params.clone())?[0]["label"],
        "packet:"
    );

    // Import scanning can stop before any dependencies are recorded, or
    // after the first broken library but before the one supplying the hint.
    fs::write(dir.path().join("broken.bx"), "pub fn unfinished(")?;
    for (version, text, before, after) in [
        (2, format!("{source} use broken::"), "packet", "frame"),
        (3, format!("use broken; {source}"), "frame", "word"),
    ] {
        editor.change(&caller, version, &text)?;
        assert_eq!(
            editor.query("inlayHint", params.clone())?[0]["label"],
            format!("{before}:")
        );
        fs::write(&path, library.replace("data", after))?;
        editor.watched_file(&bus, FileChangeType::CHANGED)?;
        editor.hint_refresh()?;
        assert_eq!(
            editor.query("inlayHint", params.clone())?[0]["label"],
            format!("{after}:")
        );
    }
    editor.shutdown()
}

#[test]
fn inlay_hints_show_source_names_not_internal_type_identities() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    fs::write(
        dir.path().join("bus.bx"),
        "pub struct Packet<T> { data: T }",
    )?;
    fs::create_dir(dir.path().join("pkg"))?;
    fs::write(
        dir.path().join("pkg/wire.x"),
        "struct Hidden { value: u8 } pub struct Frame { data: Hidden } pub fn id(value: u8) -> u8 { value }",
    )?;
    let uri = folder.join("reader.bx")?;
    let source = r#"use bus::Packet;
use pkg::wire;
fn read(p: Packet<u8>, f: wire::Frame) -> u8 {
    let q = (p, f);
    let h = f.data;
    wire::id(h.value + q.0.data)
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let params = json!({
        "textDocument": {"uri": uri},
        "range": Range::new(Position::default(), Position::new(6, 1))
    });
    assert_eq!(
        editor.query("inlayHint", params)?,
        json!([
            {"position": Position::new(3, 9), "label": ": (bus::Packet<u8>, pkg::wire::Frame)", "kind": 1},
            {"position": Position::new(5, 13), "label": "value:", "kind": 2, "paddingRight": true}
        ])
    );
    editor.shutdown()
}

#[test]
fn inlay_hints_use_local_module_aliases_including_inside_tuples() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    fs::write(dir.path().join("a.bx"), "pub struct Packet { x: u8 }")?;
    fs::write(dir.path().join("b.bx"), "pub struct Packet { y: u16 }")?;
    fs::write(
        dir.path().join("wire.x"),
        "pub struct Word<N: u32> { data: uN[N] }",
    )?;
    let uri = folder.join("reader.bx")?;
    let source = r#"use a as b;
use b as a;
use wire as w;
struct Local { x: u8 }
fn read(x: b::Packet, y: a::Packet, z: w::Word<8>, local: Local) -> (u8, u16, u8) {
    let pair = (x, y);
    let word = z;
    let b = x;
    let copy = b;
    type Local = a::Packet;
    let original = local;
    (pair.0.x + copy.x + original.x, pair.1.y, word.data)
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let params = json!({
        "textDocument": {"uri": uri},
        "range": Range::new(Position::default(), Position::new(12, 1))
    });
    // The names needed to label `copy` and `original` are now hidden.
    assert_eq!(
        editor.query("inlayHint", params)?,
        json!([
            {"position": Position::new(5, 12), "label": ": (b::Packet, a::Packet)", "kind": 1},
            {"position": Position::new(6, 12), "label": ": w::Word<u32:8>", "kind": 1},
            {"position": Position::new(7, 9), "label": ": b::Packet", "kind": 1}
        ])
    );
    editor.shutdown()
}

#[test]
fn inlay_hints_omit_struct_keys_that_encode_raw_parametric_values() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("stamps.bx")?;
    let source = r#"enum Phase: u2 { Cold = 0, Hot = 2 }
struct Stamp<D: s8> { data: u8 }
struct State<P: Phase> { data: u8 }
struct Bundle<P: (bool, u32)> { data: u8 }
struct Word<N: u32> { data: uN[N] }
fn read(s: Stamp<s8:-1>, p: State<Phase::Hot>, b: Bundle<{(true, u32:8)}>, w: Word<8>) -> u8 {
    let signed = s;
    let state = (p, w);
    let bundle = b;
    let word = w;
    signed.data + state.0.data + bundle.data + word.data
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let params = json!({
        "textDocument": {"uri": uri},
        "range": Range::new(Position::default(), Position::new(11, 1))
    });
    assert_eq!(
        editor.query("inlayHint", params)?,
        json!([{"position": Position::new(9, 12), "label": ": Word<8>", "kind": 1}])
    );
    editor.shutdown()
}

#[test]
fn inlay_hints_skip_types_in_parametric_definitions_regardless_of_callers() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("tag.bx")?;
    let params = json!({
        "textDocument": {"uri": uri},
        "range": Range::new(Position::default(), Position::new(5, 1))
    });
    for kind in ["fn", "#[allow(combinational_block)] block"] {
        let template = format!(
            r#"fn flag(enabled: bool) -> bool {{ enabled }}
{kind} tag<T>(x: T) -> (T, bool) {{
    let payload = x;
    let valid = true;
    (payload, flag(valid))
}}"#
        );
        let first =
            format!("{template}\n{kind} first(a: u8) -> u8 {{ let (one, _) = tag(a); one }}");
        let both =
            format!("{first}\n{kind} second(b: u16) -> u16 {{ let (two, _) = tag(b); two }}");
        let mut editor = Editor::start(&folder, json!({}), false)?;
        for (version, source) in [(1, template), (2, first), (3, both)] {
            if version == 1 {
                editor.open(&uri, version, &source)?;
            } else {
                editor.change(&uri, version, &source)?;
            }
            assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
            // Even the invariant bool is omitted. Argument names still apply.
            assert_eq!(
                editor.query("inlayHint", params.clone())?,
                json!([{
                    "position": Position::new(4, 19), "label": "enabled:",
                    "kind": 2, "paddingRight": true
                }]),
                "{kind}, version {version}"
            );
        }
        editor.shutdown()?;
    }
    Ok(())
}

#[test]
fn argument_hints_do_not_require_a_complete_body() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("generic.bx")?;
    let source = r#"fn id<T>(value: T) -> T { let y = value; y }
fn first(x: u8) -> u8 { id(x) }
fn second(x: u16) -> u16 { id(x) }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let params = json!({
        "textDocument": {"uri": uri},
        "range": Range::new(Position::default(), Position::new(3, 0))
    });
    let argument = |position: Position| json!({"position": position, "label": "value:", "kind": 2, "paddingRight": true});
    let first = argument(Position::new(1, 27));
    let second = argument(Position::new(2, 30));
    assert_eq!(
        editor.query("inlayHint", params.clone())?,
        json!([first, second])
    );

    let edit = source.replace("u16 { id(x) }", "u16 { id(x, x)");
    editor.change(&uri, 2, &edit)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics.len(), 1);
    assert_eq!(editor.query("inlayHint", params)?, json!([first]));
    editor.shutdown()
}

#[test]
fn inlay_hints_follow_import_edits_and_drop_failed_checks() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("bus.bx")?;
    let caller = folder.join("reader.bx")?;
    let source = r#"use bus::Packet;
fn read(p: Packet) -> u8 {
    let data = p.data;
    data as u8
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, "pub struct Packet { data: u16 }")?;
    editor.open(&caller, 1, source)?;
    let params = json!({
        "textDocument": {"uri": caller},
        "range": Range::new(Position::default(), Position::new(4, 1))
    });
    let hints =
        |label: &str| json!([{"position": Position::new(2, 12), "label": label, "kind": 1}]);
    assert_eq!(editor.query("inlayHint", params.clone())?, hints(": u16"));
    editor.change(&library, 2, "pub struct Packet { data: u32 }")?;
    assert_eq!(editor.query("inlayHint", params.clone())?, hints(": u32"));

    editor.change(&caller, 2, &source.replace("-> u8", "-> bool"))?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics.len(), 1);
    assert_eq!(editor.query("inlayHint", params)?, json!([]));
    editor.shutdown()
}

#[test]
fn folding_ranges_include_nested_methods_and_attached_comments() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("folds.bx")?;
    let source = r#"/// A packet.
/// Sent over the bus.
struct Packet {
    valid: bool,
}
impl Packet {
    fn ready(self) -> bool {
        self.valid
    }
}
fn idle() -> bool { false }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    let params = json!({"textDocument": {"uri": uri}});
    let expected = json!([
        {"startLine": 0, "endLine": 1, "kind": "comment"},
        {"startLine": 2, "endLine": 4},
        {"startLine": 5, "endLine": 9},
        {"startLine": 6, "endLine": 8}
    ]);
    assert_eq!(editor.query("foldingRange", params.clone())?, expected);

    // An incomplete suffix must not lose the parsed prefix's folds.
    editor.change(&uri, 2, &format!("{source}\nfn"))?;
    assert_eq!(editor.query("foldingRange", params.clone())?, expected);
    editor.change(&uri, 3, "")?;
    assert_eq!(editor.query("foldingRange", params)?, json!([]));
    editor.shutdown()
}

#[test]
fn selection_ranges_preserve_position_order_and_expand_to_the_buffer() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("selection.bx")?;
    let source = r#"struct Packet {
    /* 😀 */ valid: bool,
}
impl Packet {
    fn ready(self) -> bool {
        self.valid
    }
}
"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let positions = [
        Position::new(5, 14), // Field use.
        Position::new(1, 13), // Field declaration after a UTF-16 surrogate pair.
        Position::new(5, 2),  // Indentation inside the method.
        Position::new(8, 0),  // EOF after a trailing newline.
        Position::new(8, 99), // Past the end of the last line.
    ];
    let range = |l, c, end_l, end_c| Range::new(Position::new(l, c), Position::new(end_l, end_c));
    let file = json!({"range": range(0, 0, 8, 0)});
    let packet = json!({"range": range(0, 0, 2, 1), "parent": file});
    let field = json!({"range": range(1, 13, 1, 24), "parent": packet});
    let implementation = json!({"range": range(3, 0, 7, 1), "parent": file});
    let method = json!({"range": range(4, 4, 6, 5), "parent": implementation});
    let params = json!({"textDocument": {"uri": uri}, "positions": positions});
    assert_eq!(
        editor.query("selectionRange", params)?,
        json!([
            {"range": range(5, 13, 5, 18), "parent": method},
            {"range": range(1, 13, 1, 18), "parent": field},
            method,
            file,
            file
        ])
    );

    editor.change(&uri, 2, "")?;
    let stale = positions[0];
    let params = json!({"textDocument": {"uri": uri}, "positions": [Position::default(), stale]});
    assert_eq!(
        editor.query("selectionRange", params)?,
        json!([{"range": Range::default()}, {"range": Range::default()}])
    );
    editor.shutdown()
}

#[test]
fn document_symbols_classify_declarations_and_omit_locals() -> TestResult {
    fn outline(symbol: &DocumentSymbol) -> Value {
        let children: Vec<_> = symbol.children.iter().flatten().map(outline).collect();
        json!([symbol.name, symbol.kind, children])
    }

    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("outline.bx")?;
    let source = r#"type Word = u8;
const STEP = u8:1;
struct Counter { count: Word }
impl Counter { fn get(self) -> Word { self.count } }
enum Mode: u1 { Hold = 0, Advance = 1 }
fn increment(c: Counter) -> Word { let n = c.get(); n + STEP }
block stage(clk, x: Word) -> Word { reg saved: Word; saved := x; saved }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let reply = editor.query("documentSymbol", json!({"textDocument":{"uri":uri}}))?;
    let symbols: Vec<DocumentSymbol> = serde_json::from_value(reply)?;
    assert_eq!(
        Value::Array(symbols.iter().map(outline).collect()),
        json!([
            ["Word", SymbolKind::CLASS, []],
            ["STEP", SymbolKind::CONSTANT, []],
            [
                "Counter",
                SymbolKind::STRUCT,
                [["count", SymbolKind::FIELD, []]]
            ],
            [
                "impl Counter",
                SymbolKind::OBJECT,
                [["get", SymbolKind::METHOD, []]]
            ],
            [
                "Mode",
                SymbolKind::ENUM,
                [
                    ["Hold", SymbolKind::ENUM_MEMBER, []],
                    ["Advance", SymbolKind::ENUM_MEMBER, []],
                ]
            ],
            ["increment", SymbolKind::FUNCTION, []],
            ["stage", SymbolKind::FUNCTION, []],
        ])
    );
    editor.shutdown()
}

#[test]
fn checked_methods_follow_computed_receivers_across_imports() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("bus.bx")?;
    let caller = folder.join("reader.bx")?;
    let bus = r#"pub struct Packet { valid: bool }
impl Packet {
    /// Copy a packet.
    pub fn copy(self) -> Self { self }
}"#;
    let source = r#"use bus::Packet;
struct Other { copy: bool }
impl Other { fn copy(self) -> Self { self } }
fn id<T>(x: T) -> T { x }
fn read(p: Packet, xs: Packet[2], o: Other) -> (Packet, Packet, bool) {
    (id(p).copy(), xs[0].copy(), id(o).copy().copy)
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, bus)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let at = |needle| cursor(&caller, source, needle);
    let range = |line, start, end| Range::new(Position::new(line, start), Position::new(line, end));
    let sites = [
        ("copy(), xs", range(5, 11, 15)),
        ("copy(), id", range(5, 25, 29)),
    ];
    let highlights = sites.map(|(_, site)| json!({"range":site}));
    for (needle, site) in sites {
        // Only the caller's two Packet calls, not the imported definition
        // or the other receiver's same-spelled method and field.
        assert_eq!(
            editor.query("documentHighlight", at(needle))?,
            json!(highlights)
        );
        assert_eq!(
            editor.query("definition", at(needle))?,
            json!({"uri":library,"range":range(3, 11, 15)})
        );
        assert_eq!(
            editor.query("typeDefinition", at(needle))?,
            json!({"uri":library,"range":range(0, 11, 17)})
        );
        let hover = editor.query("hover", at(needle))?;
        assert_eq!(hover["range"], json!(site));
        assert_eq!(
            hover["contents"]["value"],
            "```bx\npub fn copy(self) -> Self\n```\n\nCopy a packet."
        );
    }
    // Neither Other's method nor its namesake field belongs to Packet.
    for (site, decl) in [("copy().", "copy(self)"), ("copy)", "copy:")] {
        let def = editor.query("definition", at(site))?;
        assert_eq!(def["uri"], json!(caller));
        assert_eq!(def["range"]["start"], at(decl)["position"]);
    }
    let refs = sites.map(|(_, site)| json!({"uri":caller,"range":site}));
    for mut query in [
        cursor(&library, bus, "copy(self)"),
        at("copy(), xs"),
        at("copy(), id"),
    ] {
        query["context"] = json!({"includeDeclaration":false});
        assert_eq!(editor.query("references", query)?, json!(refs));
    }
    editor.shutdown()
}

#[test]
fn methods_follow_the_receiver_across_unsaved_impl_edits() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("arb.bx")?;
    let caller = folder.join("caller.bx")?;
    let types = r#"pub struct Arbiter { ready: bool }
pub struct Selection { valid: bool }
pub struct State { arbiter: Arbiter }
"#;
    let methods = r#"impl Arbiter {
    /// Pick the next request.
    pub fn select(self) -> Selection { Selection { valid: self.ready } }
}
impl Selection {
    pub fn select(self) -> Self { self }
}"#;
    let lib = format!("{types}{methods}");
    let source = r#"use arb::State;
fn read(s: State) -> bool {
    let chosen = s.arbiter.select();
    chosen.select().valid
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, types)?;
    editor.open(&caller, 1, source)?;
    let at = |needle| cursor(&caller, source, needle);
    let decl = |needle| cursor(&library, &lib, needle);
    let call = at("select();");
    assert!(editor.query("definition", call.clone())?.is_null());
    editor.change(&library, 2, &lib)?;
    for (site, name) in [
        (call.clone(), "select(self) -> Selection"),
        (at("select().valid"), "select(self) -> Self"),
        (at("valid"), "valid: bool"),
        (decl("ready }"), "ready: bool"),
        (decl("Self {"), "Selection { valid: bool"),
    ] {
        let def = editor.query("definition", site)?;
        assert_eq!(def["uri"], json!(library), "{name}");
        assert_eq!(def["range"]["start"], decl(name)["position"], "{name}");
    }
    let hover = editor.query("hover", call.clone())?;
    assert_eq!(
        hover["contents"]["value"],
        "```bx\npub fn select(self) -> Selection\n```\n\nPick the next request."
    );
    let mut refs = call.clone();
    refs["context"] = json!({"includeDeclaration":false});
    let hits = editor.query("references", refs)?;
    assert_eq!(hits.as_array().unwrap().len(), 1);
    assert_eq!(hits[0]["range"]["start"], call["position"]);
    let outline = editor.query("documentSymbol", json!({"textDocument":{"uri":library}}))?;
    assert_eq!(outline[3]["name"], "impl Arbiter");
    assert_eq!(outline[3]["children"][0]["name"], "select");
    assert_eq!(
        outline[3]["children"][0]["kind"],
        json!(lsp_types::SymbolKind::METHOD)
    );
    editor.change(&library, 3, types)?;
    assert!(editor.query("definition", call)?.is_null());
    editor.shutdown()
}

#[test]
fn implementations_follow_imported_types_and_unsaved_impl_blocks() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let library = folder.join("bus.bx")?;
    let caller = folder.join("reader.bx")?;
    let types = r#"pub struct Packet { valid: bool }
pub type Frame = Packet;"#;
    let bus = format!(
        r#"{types}
impl Packet {{ fn copy(self) -> Self {{ self }} }}
struct Other {{ valid: bool }}
impl Other {{ fn copy(self) -> Self {{ self }} }}
impl Packet {{ fn ready(self) -> bool {{ self.valid }} }}"#
    );
    let source = r#"use bus as wire;
struct Packet { valid: bool }
impl Packet { fn local(self) -> bool { self.valid } }
fn read(p: wire::Frame) -> bool { let q = p; q.valid }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&library, 1, types)?;
    editor.open(&caller, 1, source)?;
    let at = |needle| cursor(&caller, source, needle);
    assert_eq!(editor.query("implementation", at("Frame"))?, json!([]));

    editor.change(&library, 2, &bus)?;
    assert_eq!(editor.diagnostics(&library)?.diagnostics, []);
    let location = |uri: &Url, line| {
        json!({
            "uri":uri, "range":Range::new(Position::new(line, 0), Position::new(line, 4))
        })
    };
    let expected = json!([location(&library, 2), location(&library, 5)]);
    for query in [
        at("Frame"),
        at("q.valid"),
        cursor(&library, &bus, "Packet"),
        cursor(&library, &bus, "Self"),
    ] {
        assert_eq!(editor.query("implementation", query)?, expected);
    }
    assert_eq!(
        editor.query("implementation", at("Packet"))?,
        json!([location(&caller, 2)])
    );
    editor.change(&library, 3, types)?;
    assert_eq!(editor.query("implementation", at("q.valid"))?, json!([]));
    editor.shutdown()
}

#[test]
fn struct_references_include_self_return_types_only_in_its_impls() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("packet.bx")?;
    let source = r#"struct Packet { valid: bool }
struct Other { valid: bool }
impl Packet { fn copy(self) -> Self { self } }
impl Other { fn copy(self) -> Self { self } }
impl Packet { fn keep(self) -> Self { self } }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);

    let range = |line, start, end| Range::new(Position::new(line, start), Position::new(line, end));
    let refs = [
        range(0, 7, 13),
        range(2, 5, 11),
        range(2, 31, 35),
        range(4, 5, 11),
        range(4, 31, 35),
    ]
    .map(|site| json!({"uri":uri,"range":site}));
    for needle in ["Packet", "Self"] {
        let mut query = cursor(&uri, source, needle);
        query["context"] = json!({"includeDeclaration":true});
        assert_eq!(editor.query("references", query.clone())?, json!(refs));
        query["context"] = json!({"includeDeclaration":false});
        assert_eq!(editor.query("references", query)?, json!(&refs[1..]));
    }
    editor.shutdown()
}

#[test]
fn impl_methods_are_scoped_to_their_receiver() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("arb.bx")?;
    let source = r#"struct Selection { word: u8 }
fn pick(s: Selection) -> u8 {
    let north_word = s.choose().north_word();
    north_word
}
impl Selection { fn choose(self) -> Self { self } }
impl Selection { fn north_word(self) -> u8 { self.word } }
"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    let at = |needle| cursor(&uri, source, needle);
    for (site, expected) in [
        ("north_word();", "north_word(self)"),
        ("north_word\n", "north_word ="),
        ("word }", "word: u8"),
    ] {
        let def = editor.query("definition", at(site))?;
        assert_eq!(def["range"]["start"], at(expected)["position"], "{site}");
    }
    let ty = editor.query("typeDefinition", at("choose()."))?;
    assert_eq!(ty["range"]["start"], at("Selection { word")["position"]);
    editor.shutdown()
}

#[test]
fn grouped_receiver_distinguishes_a_method_from_its_namesake_field() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("word.bx")?;
    let source = r#"struct Word { value: u8 }
impl Word { fn value(self) -> Self { self } }
fn read(x: Word) -> u8 { (x).value().value }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let at = |needle| cursor(&uri, source, needle);
    let check_definitions = |editor: &mut Editor| -> TestResult {
        for (site, decl) in [("value().", "value(self)"), ("value }", "value: u8")] {
            let def = editor.query("definition", at(site))?;
            assert_eq!(def["range"]["start"], at(decl)["position"], "{site}");
        }
        Ok(())
    };
    check_definitions(&mut editor)?;
    // An unfinished edit removes the checked selections. The source
    // declarations alone should still distinguish both occurrences.
    editor.change(&uri, 2, &format!("{source}\nfn unfinished("))?;
    assert!(!editor.diagnostics(&uri)?.diagnostics.is_empty());
    check_definitions(&mut editor)?;
    editor.shutdown()
}

#[test]
fn match_patterns_distinguish_constant_uses_from_arm_local_bindings() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("patterns.bx")?;
    let source = r#"const TAG = u8:3;
fn pick(p: (u8, u8)) -> u8 {
    match p {
        (TAG, byte) => byte,
        (_, byte) => byte + u8:1,
    }
}"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let at = |needle| cursor(&uri, source, needle);
    for (site, decl) in [
        ("TAG,", "TAG ="),
        ("byte,", "byte) => byte,"),
        ("byte +", "byte) => byte +"),
    ] {
        let def = editor.query("definition", at(site))?;
        assert_eq!(def["range"]["start"], at(decl)["position"], "{site}");
    }
    let mut params = at("byte) => byte,");
    params["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", params)?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["range"]["start"], at("byte,")["position"]);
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
    let at = |needle| cursor(&library, source, needle);
    let hover = editor.query("hover", at("echo"))?;
    assert_eq!(
        hover["contents"]["value"],
        "```bx\npub fn echo(x:u8) -> u8\n```"
    );
    for (word, decl, columns) in [("x +", "x:u8", [12, 34]), ("x }", "x =", [30, 44])] {
        let def = editor.query("definition", at(word))?;
        assert_eq!(def["range"]["start"], at(decl)["position"]);
        let expected = columns.map(|col| {
            json!({
                "range":Range::new(Position::new(2, col), Position::new(2, col + 1))
            })
        });
        for needle in [word, decl] {
            assert_eq!(
                editor.query("documentHighlight", at(needle))?,
                json!(expected)
            );
        }
    }
    assert!(editor.query("documentHighlight", at("Detached"))?.is_null());
    let mut params = at("echo");
    params["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", params.clone())?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["uri"], json!(caller));
    params["context"]["includeDeclaration"] = json!(true);
    let refs = editor.query("references", params)?;
    assert_eq!(refs.as_array().unwrap().len(), 2);
    editor.shutdown()
}

#[test]
fn hover_distinguishes_block_docs_from_comment_contents() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("comments.bx")?;
    let source = r#"/**
 * One **packet**.
 *
 * Ready for transfer.
 */
#[derive(ToBits)]
pub struct Packet { valid: bool }
/** **Ready** for a transfer. */
pub struct Ready { valid: bool }
/* Ordinary block comment.
/// This is not a doc comment. */
pub struct Status { valid: bool }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    for (name, expected) in [
        (
            "Packet",
            "```bx\npub struct Packet\n```\n\nOne **packet**.\n\nReady for transfer.",
        ),
        (
            "Ready {",
            "```bx\npub struct Ready\n```\n\n**Ready** for a transfer.",
        ),
        ("Status", "```bx\npub struct Status\n```"),
    ] {
        let hover = editor.query("hover", cursor(&uri, source, name))?;
        assert_eq!(hover["contents"]["value"], expected, "{name}");
    }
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
    let at = cursor(&uri, source, "x }");
    let hover = editor.query("hover", at.clone())?;
    assert_eq!(hover["range"]["start"], at["position"]);
    assert_eq!(hover["contents"]["value"], "```bx\nx:u8\n```");
    assert!(
        editor
            .query("hover", cursor(&uri, source, "x */"))?
            .is_null()
    );

    // A local edit must invalidate both the signature and the token positions.
    let changed = source.replace("u8", "u16");
    editor.change(&uri, 2, &changed)?;
    let hover = editor.query("hover", cursor(&uri, &changed, "x }"))?;
    assert_eq!(hover["contents"]["value"], "```bx\nx:u16\n```");
    editor.shutdown()
}

#[test]
fn unannotated_dslx_constant_navigates_to_its_constructor_and_field() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("reader.bx")?;
    let library = folder.join("wire.x")?;
    let wire = r#"pub struct Packet { valid: bool }
pub const DEFAULT = Packet { valid: true };"#;
    fs::write(dir.path().join("wire.x"), wire)?;
    let source = "use wire::DEFAULT; fn read() -> bool { DEFAULT.valid }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    for (method, occurrence, declaration) in [
        ("typeDefinition", "DEFAULT.valid", "Packet {"),
        ("definition", "valid }", "valid: bool"),
    ] {
        let target = editor.query(method, cursor(&uri, source, occurrence))?;
        assert_eq!(target["uri"], json!(library), "{occurrence}");
        assert_eq!(
            target["range"]["start"],
            cursor(&library, wire, declaration)["position"],
            "{occurrence}"
        );
    }
    editor.shutdown()
}

#[test]
fn field_references_include_imported_dslx_function_bodies() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("reader.bx")?;
    let library = folder.join("wire.x")?;
    let wire = r#"pub struct Packet { valid: bool }
type Byte = u8;
pub fn read(p: Packet) -> bool {
    let shifted = Byte:4 >> u32:1;
    p.valid && shifted == Byte:2
}
pub fn other(valid: bool) -> bool { valid }"#;
    fs::write(dir.path().join("wire.x"), wire)?;
    // Only the reader's search path can resolve wire.x from the facade,
    // even though the facade has no let bindings to specialize.
    fs::create_dir(dir.path().join("pkg"))?;
    fs::write(
        dir.path().join("pkg/facade.bx"),
        "use wire::Packet; pub fn ready(p: Packet) -> bool { p.valid }",
    )?;
    let source = "use wire::Packet; use pkg::facade; fn test(p: Packet) -> bool { facade::ready(p) && p.valid }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    let mut at = cursor(&uri, source, "valid }");
    at["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", at)?;
    let refs = refs.as_array().ok_or("expected references")?;
    assert_eq!(refs.len(), 3, "{refs:?}");
    assert_eq!(refs[0]["uri"], json!(folder.join("pkg/facade.bx")?));
    assert_eq!(refs[1]["uri"], json!(uri));
    assert_eq!(refs[2]["uri"], json!(library));
    assert_eq!(
        refs[2]["range"]["start"],
        cursor(&library, wire, "valid &&")["position"]
    );
    editor.shutdown()
}

#[test]
fn checking_a_caller_preserves_unopened_facade_references_to_local_dslx() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    fs::create_dir_all(dir.path().join("src/pkg"))?;
    let reader = folder.join("src/pkg/reader.bx")?;
    let facade = folder.join("src/pkg/facade.bx")?;
    let top = folder.join("src/top.bx")?;
    for path in ["src/wire.x", "src/pkg/wire.x"] {
        fs::write(dir.path().join(path), "pub struct Packet { valid: bool }")?;
    }
    let library = "use wire::Packet; pub fn ready(p: Packet) -> bool { let v = p.valid; v }";
    fs::write(dir.path().join("src/pkg/facade.bx"), library)?;
    let source = "use wire::Packet; fn ok(p: Packet) -> bool { p.valid }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&reader, 1, source)?;
    assert_eq!(editor.diagnostics(&reader)?.diagnostics, []);
    let mut at = cursor(&reader, source, "valid");
    at["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", at.clone())?;
    assert_eq!(refs.as_array().unwrap().len(), 2);
    assert_eq!(refs[0]["uri"], json!(facade));
    assert_eq!(
        refs[0]["range"]["start"],
        cursor(&facade, library, "valid")["position"]
    );
    assert_eq!(refs[1]["uri"], json!(reader));
    assert_eq!(refs[1]["range"]["start"], at["position"]);

    // The caller checks the same facade against src/wire.x, not src/pkg/wire.x.
    editor.open(
        &top,
        1,
        "use pkg::facade; use wire::Packet; fn read(p: Packet) -> bool { facade::ready(p) }",
    )?;
    assert_eq!(editor.diagnostics(&top)?.diagnostics, []);
    assert_eq!(editor.query("references", at)?, refs);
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
        let target = editor.query("definition", at.clone())?;
        assert_eq!(target["uri"], json!(library));
        assert_eq!(target["range"]["start"], json!(Position::new(2, 2)));
        let hover = editor.query("hover", at)?;
        assert_eq!(
            hover["contents"]["value"],
            "```bx\nvalid: bool\n```\n\nFrom DSLX."
        );
    }
    editor.shutdown()
}

#[test]
fn navigation_uses_parser_boundaries_and_projected_types() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("test.bx")?;
    let source = r#"struct Mask<N: u32> { value: bits[N] }
block masked<M: Mask<128>>(x: uN[128]) -> uN[128] { x ^ M.value }
pub block circuit(clk, x: u8) -> u8 { x }
struct Inner { valid: bool }
struct Outer { inner: Inner, valid: u8 }
fn wrap<N: u8>(v: bool) -> Outer {
    Outer { inner: Inner { valid: v }, valid: N }
}
fn read(v: bool) -> bool {
    let x = wrap<u8:0>(v).inner;
    x.valid
}
struct Output<W: u32> { pop_valid: bool, data: uN[W] }
fn send<W: u32>(v: bool, d: uN[W]) -> Output<W> {
    Output<W> { pop_valid: v, data: d }
}
enum Op: u1 { Fast = 0, Slow = 1 }
fn test_flag(op: Op) -> bool { let fast = op == Op::Fast; fast }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    let at = |needle| cursor(&uri, source, needle);
    let symbols = editor.query("documentSymbol", json!({"textDocument":{"uri":uri}}))?;
    assert_eq!(symbols[1]["name"], "masked");
    assert_eq!(symbols[2]["name"], "circuit");
    for (use_site, decl) in [
        ("valid\n}", "valid: bool"),
        ("pop_valid: v", "pop_valid: bool"),
    ] {
        let def = editor.query("definition", at(use_site))?;
        assert_eq!(def["range"]["start"], at(decl)["position"], "{use_site}");
    }
    assert!(editor.query("typeDefinition", at("fast }"))?.is_null());
    editor.shutdown()
}

#[test]
fn patterns_local_types_callbacks_and_qualified_externs() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("scopes.bx")?;
    let source = r#"struct Taps { saved: u8, live: u8 }
type Word = u16;
fn read(data: Taps) -> u8 {
    type Word = u8;
    let Taps { saved: data, live }: Taps = data;
    let a: Word = data + live;
    a
}
const OFFSET = u8:7;
fn lanes(xs: u8[2]) -> u8[2] { map(xs, |OFFSET| OFFSET + u8:1) }
fn shifted(xs: u8[2]) -> u8[2] { map(xs, |x| x + OFFSET) }
fn sum(xs: u8[2]) -> u8 { fold(xs, u8:0, |acc, x| acc + x) }
extern fn arithmetic::transform(x: u8) -> u8;
extern fn logic::transform(y: u8) -> u8;
extern fn transform(z: u8) -> u8;
block top(clk, x: u8) -> u8 { arithmetic::transform(x) + logic::transform(x) - transform(x) }
"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    let at = |needle| cursor(&uri, source, needle);
    for (use_site, decl) in [
        ("Word = data", "Word = u8"),
        ("Taps = data", "Taps { saved: u8"),
        ("saved: data", "saved: u8"),
        ("data;", "data: Taps"),
        ("data +", "data, live"),
        ("live;", "live }"),
        ("OFFSET +", "OFFSET|"),
        ("acc +", "acc, x"),
        ("x) }\nextern", "x| acc"),
        ("transform(x) +", "transform(x: u8)"),
        ("transform(x) -", "transform(y: u8)"),
        ("transform(x) }", "transform(z: u8)"),
    ] {
        let def = editor.query("definition", at(use_site))?;
        assert_eq!(def["range"]["start"], at(decl)["position"], "{use_site}");
    }
    let mut params = at("OFFSET =");
    params["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", params)?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["range"]["start"], at("OFFSET) }")["position"]);
    let symbols = editor.query("documentSymbol", json!({"textDocument":{"uri":uri}}))?;
    let names: Vec<_> = symbols
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .filter(|name| name.ends_with("transform"))
        .collect();
    assert_eq!(
        names,
        ["arithmetic::transform", "logic::transform", "transform"]
    );
    editor.shutdown()
}

#[test]
fn block_callbacks_shadow_inputs_only_inside_the_lambda() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("callbacks.bx")?;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    let source = "block b(clk, xs: u8[2], x: u8) -> u8[2] { map(xs, |x| x) }";
    editor.open(&uri, 1, source)?;
    let at = |needle| cursor(&uri, source, needle);
    let def = editor.query("definition", at("x)"))?;
    assert_eq!(def["range"]["start"], at("x|")["position"]);
    let mut input = at("x: u8");
    input["context"] = json!({"includeDeclaration":false});
    assert_eq!(editor.query("references", input)?, json!([]));

    for (version, op) in [(2, "fold"), (3, "rfold")] {
        let source = format!(
            "block b(clk, xs: u8[2], acc: u8, x: u8) -> u8 {{
    let sum = {op}(xs, acc, ((|acc, x| acc + x)),);
    sum + x
}}"
        );
        editor.change(&uri, version, &source)?;
        let at = |needle| cursor(&uri, &source, needle);
        for (use_site, binding) in [
            ("acc +", "acc, x|"),
            ("x))", "x|"),
            ("acc, ((", "acc: u8"),
            ("x\n", "x: u8"),
        ] {
            let def = editor.query("definition", at(use_site))?;
            assert_eq!(
                def["range"]["start"],
                at(binding)["position"],
                "{op} {use_site}"
            );
        }
    }
    editor.shutdown()
}

#[test]
fn local_aliases_and_destructured_callback_fields_resolve_to_their_bindings() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("bindings.bx")?;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    let source = r#"struct Packet { valid: bool }
type Alias = u8;
fn read(x: Packet) -> bool {
    type Alias = Packet;
    let p: Alias = x;
    p.valid
}
block b(clk, xs: Packet[2]) -> bool[2] {
    map(xs, |x| {
        let Packet { valid: v } = x;
        v
    })
}"#;
    editor.open(&uri, 1, source)?;
    let diagnostics = editor.diagnostics(&uri)?;
    assert!(
        diagnostics
            .diagnostics
            .iter()
            .all(|d| d.severity != Some(DiagnosticSeverity::ERROR)),
        "{diagnostics:?}"
    );
    let at = |needle| cursor(&uri, source, needle);
    for (method, use_site, binding) in [
        ("definition", "Alias = x", "Alias = Packet"),
        ("typeDefinition", "p.valid", "Packet { valid: bool"),
        ("definition", "valid\n", "valid: bool"),
        ("definition", "v\n", "v }"),
    ] {
        let def = editor.query(method, at(use_site))?;
        assert_eq!(def["range"]["start"], at(binding)["position"], "{use_site}");
    }
    let hover = editor.query("hover", at("Alias = x"))?;
    assert_eq!(
        hover["contents"]["value"],
        "```bx\ntype Alias = Packet\n```"
    );
    let mut binding = at("v }");
    binding["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", binding)?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["range"]["start"], at("v\n")["position"]);
    editor.shutdown()
}

#[test]
fn builtins_ignore_test_names_and_later_imports() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("calls.bx")?;
    fs::write(dir.path().join("ops.bx"), "pub fn map() -> u8 { u8:4 }")?;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    let source = "fn f(x: u8) -> u8[1] { map([x], |v| v) }\nuse ops::map; fn g() -> u8 { map() }";
    editor.open(&uri, 1, source)?;
    assert!(
        editor
            .query("definition", cursor(&uri, source, "map(["))?
            .is_null()
    );
    assert_eq!(
        editor.query("definition", cursor(&uri, source, "map() }"))?["uri"],
        json!(folder.join("ops.bx")?)
    );
    let mut params = cursor(&uri, source, "map() }");
    params["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", params)?;
    let positions: Vec<_> = refs
        .as_array()
        .unwrap()
        .iter()
        .map(|loc| loc["range"]["start"].clone())
        .collect();
    assert_eq!(
        positions,
        [
            cursor(&uri, source, "map;")["position"].clone(),
            cursor(&uri, source, "map() }")["position"].clone()
        ]
    );
    let source = "#[test] fn map() {} block demo(clk, xs: u8[2]) -> u8[2] { map(xs, |x| x + x) }";
    editor.change(&uri, 2, source)?;
    assert!(
        editor
            .query("definition", cursor(&uri, source, "map(xs"))?
            .is_null()
    );
    let source = r#"fn reverse(x: u8) -> u8 { rev(x) }
#[allow(combinational_block)]
block demo(x: u8) -> u8 { reverse(x) + rev::map() }
use ops as rev;"#;
    editor.change(&uri, 3, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    assert!(
        editor
            .query("definition", cursor(&uri, source, "rev("))?
            .is_null()
    );
    assert_eq!(
        editor.query("definition", cursor(&uri, source, "map()"))?["uri"],
        json!(folder.join("ops.bx")?)
    );
    editor.shutdown()
}

#[test]
fn transitive_navigation_uses_the_callers_import_grammar() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    fs::create_dir(dir.path().join("pkg"))?;
    let caller = folder.join("top.bx")?;
    let facade = folder.join("pkg/facade.bx")?;
    let library = r#"use wire as w;
pub fn id(p: w::Packet<(u8, u8)>) -> w::Packet<(u8, u8)> { p }
pub struct Frame { valid: bool }"#;
    fs::write(dir.path().join("pkg/facade.bx"), library)?;
    fs::write(
        dir.path().join("wire.bx"),
        "pub struct Packet<T> { data: T }",
    )?;
    fs::write(
        dir.path().join("pkg/wire.bx"),
        "pub struct Packet<N: u32> { data: uN[N] }",
    )?;
    let source = "use pkg::facade as api; fn read(p: api::Frame) -> bool { p.valid }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    let field = cursor(&caller, source, "valid");
    let definition = editor.query("definition", field.clone())?;
    assert_eq!(definition["uri"], json!(facade));

    // The facade is invalid as its own root. It must still be navigable
    // using the type-parameter grammar visible to top.bx.
    editor.open(&facade, 1, library)?;
    assert_eq!(editor.diagnostics(&facade)?.diagnostics.len(), 1);
    assert_eq!(editor.query("definition", field.clone())?, definition);
    let mut at = field;
    at["context"] = json!({"includeDeclaration": true});
    let refs = editor.query("references", at)?;
    let refs = refs.as_array().unwrap();
    assert_eq!(refs.len(), 2);
    assert!(refs.contains(&definition));
    editor.shutdown()
}

#[test]
fn unresolved_generic_call_keeps_later_declarations_navigable() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let caller = folder.join("caller.bx")?;
    fs::write(dir.path().join("wire.x"), "pub const N = u32:1;")?;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    for (import, call) in [("missing", "missing::id"), ("wire::id", "id")] {
        let source = format!(
            "use {import}; fn f(x:u8) -> u8 {{ {call}::<u8>(x) }} pub fn later() -> u8 {{ u8:1 }}"
        );
        editor.open(&caller, 1, &source)?;
        assert_eq!(editor.diagnostics(&caller)?.diagnostics.len(), 1);
        let at = cursor(&caller, &source, "later");
        assert_eq!(
            editor.query("definition", at.clone())?["range"]["start"],
            at["position"]
        );
        editor.close(&caller)?;
        assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    }
    editor.shutdown()
}

#[test]
fn transitive_imports_keep_the_callers_root_and_follow_dslx_aliases() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    fs::create_dir_all(dir.path().join("src/pkg"))?;
    let uri = folder.join("src/top.bx")?;
    let facade = folder.join("src/pkg/facade.bx")?;
    let library = r#"use wire::Packet;
pub type Frame = Packet;
pub fn ready(p: Packet) -> bool { let v = p.valid; v }"#;
    fs::write(dir.path().join("src/pkg/facade.bx"), library)?;
    let wire = "pub struct Packet { valid: bool }";
    for path in ["src/wire.bx", "src/pkg/wire.bx"] {
        fs::write(dir.path().join(path), wire)?;
    }
    let source = r#"use pkg::facade;
use pkg::wire as local;
fn read(p: facade::Frame, l: local::Packet) -> bool { p.valid && l.valid }"#;
    let mut editor = Editor::start(&folder, json!({"importPaths":["lib"]}), false)?;
    editor.open(&uri, 1, source)?;
    assert_eq!(editor.diagnostics(&uri)?.diagnostics, []);
    // The caller sees both packets. Only l.valid and the facade's standalone
    // p.valid refer to pkg/wire, even before the facade is opened.
    let local = folder.join("src/pkg/wire.bx")?;
    editor.open(&local, 1, wire)?;
    let mut at = cursor(&local, wire, "valid:");
    at["context"] = json!({"includeDeclaration":false});
    for opened in [false, true] {
        if opened {
            editor.open(&facade, 1, library)?;
        }
        let refs = editor.query("references", at.clone())?;
        assert_eq!(refs.as_array().unwrap().len(), 2);
        assert_eq!(refs[0]["uri"], json!(facade));
        assert_eq!(
            refs[0]["range"]["start"],
            cursor(&facade, library, "valid")["position"]
        );
        assert_eq!(refs[1]["uri"], json!(uri));
        assert_eq!(
            refs[1]["range"]["start"],
            cursor(&uri, source, "valid }")["position"]
        );
        let def = editor.query("definition", cursor(&uri, source, "valid &&"))?;
        assert_eq!(def["uri"], json!(folder.join("src/wire.bx")?));
    }

    // Shadow the facade without a watch notification. Its old body no
    // longer belongs to the caller's import graph, even for syntax lookup.
    let mut field = cursor(&uri, source, "valid &&");
    field["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", field.clone())?;
    assert_eq!(refs.as_array().unwrap().len(), 2);
    assert_eq!(refs[0]["uri"], json!(facade));
    assert_eq!(refs[1]["uri"], json!(uri));
    fs::create_dir_all(dir.path().join("lib/pkg"))?;
    fs::write(
        dir.path().join("lib/pkg/facade.bx"),
        "use wire::Packet; pub type Frame = Packet;",
    )?;
    assert_eq!(editor.query("references", field)?, json!([refs[1]]));

    fs::write(
        dir.path().join("src/leaf.x"),
        "pub struct Header { valid: bool }",
    )?;
    fs::write(
        dir.path().join("src/bus.x"),
        "import leaf as wire; pub type Payload = wire::Header;",
    )?;
    let source = "use bus::Payload; fn read(p: Payload) -> bool { p.valid }";
    editor.change(&uri, 2, source)?;
    let def = editor.query("definition", cursor(&uri, source, "valid"))?;
    assert_eq!(def["uri"], json!(folder.join("src/leaf.x")?));
    editor.shutdown()
}

#[test]
fn aliased_modules_navigate_by_binding_even_in_an_unfinished_file() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let caller = folder.join("reader.bx")?;
    for path in ["a/bus.bx", "b/bus.x"] {
        let file = dir.path().join(path);
        fs::create_dir(file.parent().unwrap())?;
        fs::write(file, "pub struct Packet { valid: bool }")?;
    }
    let source = r#"use a::bus as left;
use b::bus as right;
fn read(p: left::Packet, q: right::Packet) -> bool { p.valid && q.valid }"#;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    // Both paths end in `bus`, but only the first binds `left`.
    let highlights = [(0, 7, 10), (0, 14, 18), (2, 11, 15)].map(|(line, start, end)| {
        json!({"range": Range::new(Position::new(line, start), Position::new(line, end))})
    });
    for incomplete in [false, true] {
        if incomplete {
            editor.change(&caller, 2, &format!("{source}\nfn"))?;
        }
        for needle in ["bus as left", "left;", "left::"] {
            assert_eq!(
                editor.query("documentHighlight", cursor(&caller, source, needle))?,
                json!(highlights)
            );
        }
        for (path, occurrences) in [
            ("a/bus.bx", ["bus as left", "left;", "left::", "valid &&"]),
            ("b/bus.x", ["bus as right", "right;", "right::", "valid }"]),
        ] {
            for needle in occurrences {
                let def = editor.query("definition", cursor(&caller, source, needle))?;
                assert_eq!(def["uri"], json!(folder.join(path)?), "{needle}");
            }
        }
    }
    // The local alias is still usable when the imported file cannot lex.
    editor.open(&folder.join("a/bus.bx")?, 1, "/*")?;
    assert_eq!(
        editor.query("documentHighlight", cursor(&caller, source, "left::"))?,
        json!(highlights)
    );
    // An unfinished or conflicting import must not resolve through the
    // first import just because it has a matching name.
    for (version, source, needle) in [
        (3, "use a::bus;\nuse b::bus as ", "bus as"),
        (4, "use a::bus;\nuse b::bus as bus;", "bus as"),
        (5, "use a::bus as left;\nuse b::left::", "left::"),
    ] {
        editor.change(&caller, version, source)?;
        assert!(
            editor
                .query("definition", cursor(&caller, source, needle))?
                .is_null()
        );
    }
    editor.shutdown()
}

#[test]
fn completing_a_missing_import_does_not_require_editing_the_caller() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let uri = folder.join("incomplete.bx")?;
    let lib = folder.join("bus.bx")?;
    let source = "use bus::Packet; use unfinished::";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&uri, 1, source)?;
    let at = cursor(&uri, source, "Packet");
    assert!(editor.query("definition", at.clone())?.is_null());
    editor.open(&lib, 1, "pub struct Packet { valid: bool }")?;
    assert_eq!(editor.query("definition", at.clone())?["uri"], json!(lib));
    editor.close(&lib)?;
    assert!(editor.query("definition", at)?.is_null());
    editor.shutdown()
}

#[test]
fn public_aliases_expose_fields_and_variants_to_reference_search() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    let caller = folder.join("caller.bx")?;
    fs::write(
        dir.path().join("device.bx"),
        "struct Hidden { x: u8 } pub type Packet = Hidden; enum State: u1 { On = 1 } pub type Phase = State;",
    )?;
    let source =
        "use device::{Packet, Phase}; fn read(p: Packet) -> (u8, Phase) { (p.x, Phase::On) }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&caller, 1, source)?;
    for word in ["x,", "On)"] {
        let mut at = cursor(&caller, source, word);
        for include in [false, true] {
            at["context"] = json!({"includeDeclaration":include});
            let refs = editor.query("references", at.clone())?;
            let refs = refs.as_array().unwrap();
            assert_eq!(refs.len(), 1 + usize::from(include), "{word}");
            assert!(refs.iter().any(|loc| loc["uri"] == json!(caller)));
        }
    }
    editor.shutdown()
}

#[cfg(unix)]
#[test]
fn field_references_from_either_open_alias_use_the_callers_check() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    fs::create_dir(dir.path().join("src"))?;
    std::os::unix::fs::symlink("src", dir.path().join("alias"))?;
    let mut editor = Editor::start(&folder, json!({}), false)?;
    let wire = "pub struct Packet { valid: bool }";
    let buffers = [folder.join("src/wire.bx")?, folder.join("alias/wire.bx")?];
    for uri in &buffers {
        editor.open(uri, 1, wire)?;
    }
    let caller = folder.join("caller.bx")?;
    let source = r#"use src::wire::Packet;
fn read(p: Packet) -> bool { let (q, _) = (p, false); p.valid && q.valid }"#;
    editor.open(&caller, 1, source)?;
    assert_eq!(editor.diagnostics(&caller)?.diagnostics, []);
    for uri in &buffers {
        let mut at = cursor(uri, wire, "valid");
        at["context"] = json!({"includeDeclaration":false});
        let refs = editor.query("references", at)?;
        assert_eq!(refs.as_array().unwrap().len(), 2, "{uri}: {refs:?}");
        assert_eq!(refs[1]["uri"], json!(caller));
        assert_eq!(
            refs[1]["range"]["start"],
            cursor(&caller, source, "valid }")["position"]
        );
    }
    editor.shutdown()
}

#[cfg(unix)]
#[test]
fn reference_search_prefers_unsaved_symlink_buffers() -> TestResult {
    let dir = tempdir()?;
    let folder = Url::from_directory_path(dir.path()).unwrap();
    fs::create_dir(dir.path().join("src"))?;
    std::os::unix::fs::symlink(dir.path().join("src"), dir.path().join("alias"))?;
    let caller = folder.join("alias/caller.bx")?;
    let lib = folder.join("src/device.bx")?;
    let source = "use device; fn read() -> u8 { device::answer() }";
    fs::write(dir.path().join("src/caller.bx"), source)?;
    let library = "pub fn answer() -> u8 { u8:1 }";
    let mut editor = Editor::start(&folder, json!({}), false)?;
    editor.open(&lib, 1, library)?;
    editor.open(&caller, 1, source)?;
    let mut at = cursor(&lib, library, "answer");
    at["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", at.clone())?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["uri"], json!(caller));
    editor.change(&caller, 2, "fn read() -> u8 { u8:0 }")?;
    assert_eq!(editor.query("references", at.clone())?, json!([]));

    // When both aliases are open, a search from the library prefers the
    // same spelling as import resolution (src/ sorts after alias/).
    let direct = folder.join("src/caller.bx")?;
    editor.open(&direct, 1, source)?;
    let refs = editor.query("references", at)?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["uri"], json!(direct));

    // A selection inside alias/ still owns its ranges, not the other
    // spelling's independently edited text.
    let methods = r#"struct P { v: bool }
impl P { fn ok(self) -> bool { self.v } }
fn read(p: P) -> bool { p.ok() }"#;
    editor.change(&caller, 3, methods)?;
    let mut at = cursor(&caller, methods, "ok(self)");
    at["context"] = json!({"includeDeclaration":false});
    let refs = editor.query("references", at)?;
    assert_eq!(refs.as_array().unwrap().len(), 1);
    assert_eq!(refs[0]["uri"], json!(caller));
    assert_eq!(
        refs[0]["range"]["start"],
        cursor(&caller, methods, "ok()")["position"]
    );
    editor.shutdown()
}

#[test]
fn adding_and_removing_folders_refreshes_imports_and_references() -> TestResult {
    let first = tempdir()?;
    let second = tempdir()?;
    let root = Url::from_directory_path(first.path()).unwrap();
    let other = Url::from_directory_path(second.path()).unwrap();
    for path in ["src", "lib"] {
        fs::create_dir(second.path().join(path))?;
    }
    let caller = other.join("src/caller.bx")?;
    let lib = other.join("lib/bus.bx")?;
    let source = "use bus; fn read() -> u8 { bus::answer() }";
    let library = "pub fn answer() -> u8 { u8:1 }";
    fs::write(second.path().join("lib/bus.bx"), library)?;
    fs::write(second.path().join("src/other.bx"), source)?;
    let mut editor = Editor::start(&root, json!({"importPaths":["lib"]}), false)?;
    editor.open(&caller, 1, source)?;
    editor.open(&lib, 1, library)?;
    let at = cursor(&caller, source, "answer");
    let mut symbol = cursor(&lib, library, "answer");
    symbol["context"] = json!({"includeDeclaration":false});
    let folder = json!({"uri":other,"name":"other"});
    assert!(editor.query("definition", at.clone())?.is_null());
    editor.notify(
        "workspace/didChangeWorkspaceFolders",
        json!({"event":{"added":[folder],"removed":[]}}),
    )?;
    assert_eq!(editor.query("definition", at.clone())?["uri"], json!(lib));
    assert_eq!(
        editor
            .query("references", symbol.clone())?
            .as_array()
            .unwrap()
            .len(),
        2
    );
    editor.notify(
        "workspace/didChangeWorkspaceFolders",
        json!({"event":{"added":[],"removed":[folder]}}),
    )?;
    assert!(editor.query("definition", at)?.is_null());
    assert_eq!(editor.query("references", symbol)?, json!([]));
    editor.shutdown()
}
