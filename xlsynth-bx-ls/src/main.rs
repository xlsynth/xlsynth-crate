// SPDX-License-Identifier: Apache-2.0

//! BX diagnostics and navigation over the Language Server Protocol's stdio
//! transport.

mod workspace;

use std::error::Error;
use std::sync::Arc;

use lsp_server::{Connection, ErrorCode, Message, Notification, Request, Response};
use lsp_types::notification::{
    DidChangeTextDocument, DidChangeWatchedFiles, DidChangeWorkspaceFolders, DidCloseTextDocument,
    DidOpenTextDocument, DidSaveTextDocument, Exit, Notification as _, PublishDiagnostics,
};
use lsp_types::request::{InlayHintRefreshRequest, Request as _};
use lsp_types::{InitializeParams, Url};
use serde_json::json;

use crate::workspace::Workspace;

fn main() -> Result<(), Box<dyn Error>> {
    let (connection, threads) = Connection::stdio();
    serve(&connection)?;
    drop(connection);
    threads.join()?;
    Ok(())
}

/// Initialize the session, then process file events in the order the client
/// sent them.
fn serve(connection: &Connection) -> Result<(), Box<dyn Error>> {
    let (id, params) = connection.initialize_start()?;
    let params: InitializeParams = serde_json::from_value(params)?;
    let capabilities = params.capabilities.workspace.as_ref();
    let watch_files = capabilities
        .and_then(|workspace| workspace.did_change_watched_files.as_ref())
        .and_then(|watch| watch.dynamic_registration)
        == Some(true);
    let refresh_hints = capabilities
        .and_then(|workspace| workspace.inlay_hint.as_ref())
        .and_then(|hints| hints.refresh_support)
        == Some(true);
    let mut workspace = Workspace::new(params)?;
    connection.initialize_finish(
        id,
        json!({
            "capabilities": {
                "positionEncoding": "utf-16",
                "definitionProvider": true,
                "typeDefinitionProvider": true,
                "implementationProvider": true,
                "hoverProvider": true,
                "referencesProvider": true,
                "documentHighlightProvider": true,
                "documentSymbolProvider": true,
                "inlayHintProvider": true,
                "foldingRangeProvider": true,
                "selectionRangeProvider": true,
                "workspace": { "workspaceFolders": { "supported": true, "changeNotifications": true } },
                "textDocumentSync": { "openClose": true, "change": 1, "save": true }
            },
            "serverInfo": { "name": "xlsynth-bx-ls", "version": env!("CARGO_PKG_VERSION") }
        }),
    )?;
    if watch_files {
        let request = Request::new(
            1.into(),
            "client/registerCapability".into(),
            json!({
                "registrations": [{
                    "id": "bx-import-files",
                    "method": DidChangeWatchedFiles::METHOD,
                    "registerOptions": { "watchers": [{"globPattern":"**/*.bx"},{"globPattern":"**/*.x"}] }
                }]
            }),
        );
        connection.sender.send(request.into())?;
    }
    // A workspace walk must not hold up hovers, edits or diagnostics.
    // Bound queued snapshots when the user repeats a reference request.
    let (search, pending) = std::sync::mpsc::sync_channel::<(Workspace, Request)>(1);
    // Shutdown drops the search writer. A worker blocked in a file read
    // must not keep the stdio thread alive while the client exits.
    let writer = Arc::new(connection.sender.clone());
    let responses = Arc::downgrade(&writer);
    std::thread::spawn(move || {
        let cancelled = || responses.strong_count() == 0;
        for (snapshot, request) in pending {
            if cancelled() {
                break;
            }
            let response = snapshot.navigation(request, cancelled);
            let Some(writer) = responses.upgrade() else {
                break;
            };
            if writer.send(response.into()).is_err() {
                break;
            }
        }
    });
    let mut search_writer = Some(writer);
    let mut request_id = 1; // File watcher registration uses ID 1.
    for message in &connection.receiver {
        let shutdown = search_writer.is_none();
        match message {
            Message::Request(request) => {
                let response = if shutdown {
                    Response::new_err(
                        request.id,
                        ErrorCode::InvalidRequest as i32,
                        "Server is shutting down".into(),
                    )
                } else if request.method == "shutdown" {
                    search_writer = None;
                    Response::new_ok(request.id, ())
                } else if request.method == "textDocument/references" {
                    let id = request.id.clone();
                    if search
                        .try_send((workspace.reference_snapshot(), request))
                        .is_ok()
                    {
                        continue;
                    }
                    Response::new_err(
                        id,
                        ErrorCode::ServerCancelled as i32,
                        "Reference search busy".into(),
                    )
                } else {
                    workspace.navigation(request, || false)
                };
                connection.sender.send(response.into())?;
            }
            Message::Notification(notification) => {
                if notification.method == Exit::METHOD {
                    return if shutdown {
                        Ok(())
                    } else {
                        Err("client exited without a shutdown request".into())
                    };
                }
                if shutdown {
                    continue;
                }
                let buffer_edit = matches!(
                    notification.method.as_str(),
                    DidOpenTextDocument::METHOD | DidChangeTextDocument::METHOD
                );
                let changed = match file_event(&mut workspace, notification) {
                    Ok(changed) => changed,
                    Err(error) => {
                        eprintln!("xlsynth-bx-ls: invalid file notification: {error}");
                        continue;
                    }
                };
                let updates = workspace.recheck(&changed, buffer_edit);
                for params in updates.diagnostics {
                    connection.sender.send(
                        Notification::new(PublishDiagnostics::METHOD.to_owned(), params).into(),
                    )?;
                }
                if refresh_hints && updates.refresh_hints {
                    request_id += 1;
                    let request = Request::new(
                        request_id.into(),
                        InlayHintRefreshRequest::METHOD.to_owned(),
                        (),
                    );
                    connection.sender.send(request.into())?;
                }
            }
            Message::Response(response) => {
                if let Some(error) = response.error {
                    eprintln!(
                        "xlsynth-bx-ls: server request {} failed: {}",
                        response.id, error.message
                    );
                }
            }
        }
    }
    Err("client disconnected before shutdown".into())
}

/// Decode a file notification before changing any document state.
fn file_event(
    workspace: &mut Workspace,
    notification: Notification,
) -> Result<Vec<Url>, serde_json::Error> {
    Ok(match notification.method.as_str() {
        DidOpenTextDocument::METHOD => {
            let p: lsp_types::DidOpenTextDocumentParams =
                serde_json::from_value(notification.params)?;
            workspace.open(p.text_document)
        }
        DidChangeTextDocument::METHOD => {
            let p: lsp_types::DidChangeTextDocumentParams =
                serde_json::from_value(notification.params)?;
            workspace.change(p)
        }
        DidCloseTextDocument::METHOD => {
            let p: lsp_types::DidCloseTextDocumentParams =
                serde_json::from_value(notification.params)?;
            workspace.close(&p.text_document.uri)
        }
        DidSaveTextDocument::METHOD => {
            let p: lsp_types::DidSaveTextDocumentParams =
                serde_json::from_value(notification.params)?;
            vec![p.text_document.uri]
        }
        DidChangeWorkspaceFolders::METHOD => {
            let p: lsp_types::DidChangeWorkspaceFoldersParams =
                serde_json::from_value(notification.params)?;
            workspace.folders_changed(p.event)
        }
        DidChangeWatchedFiles::METHOD => {
            let p: lsp_types::DidChangeWatchedFilesParams =
                serde_json::from_value(notification.params)?;
            p.changes
                .into_iter()
                .map(|event| event.uri)
                .collect::<Vec<Url>>()
        }
        _ => Vec::new(), // Notifications for other capabilities need no response.
    })
}
