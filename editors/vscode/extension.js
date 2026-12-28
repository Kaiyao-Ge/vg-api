const vscode = require('vscode');
const path = require('node:path');

let client;
let pending = Promise.resolve();

// Use the server's resolved paths, including the standard library outside the workspace.
// Reuse the client's synchronization (including documents already open at startup),
// but leave C/C++ hover, completion and other language features to the C/C++ extension.
function nativeSources(client) {
    return {
        getState: () => ({kind: 'static'}),
        fillClientCapabilities() {},
        clear() {}, // The registered client features own their subscriptions.
        initialize(capabilities) {
            const sources = capabilities.experimental?.vgSources;
            if (!sources?.length) return;
            const documentSelector = [], watchers = [];
            for (const source of sources) {
                const file = vscode.Uri.parse(source).fsPath;
                const base = vscode.Uri.file(path.dirname(file));
                const pattern = path.basename(file).replace(/[[\]{}*?]/g, '[$&]');
                watchers.push({globPattern: {baseUri: base.toString(), pattern}});
                for (const language of ['c', 'cpp'])
                    documentSelector.push({language, scheme: 'file', pattern: new vscode.RelativePattern(base, pattern)});
            }
            for (const method of ['didOpen', 'didChange', 'didSave', 'didClose', 'definition', 'references'])
                client.getFeature('textDocument/' + method).initialize(capabilities, documentSelector);
            client.getFeature('workspace/didChangeWatchedFiles').register({id: 'vg-native', registerOptions: {watchers}});
        }
    };
}

async function stop() {
    const current = client;
    client = undefined;
    if (current) await current.dispose();
}

exports.activate = function (context) {
    const {workspace, window} = vscode;
    const watcher = workspace.createFileSystemWatcher('**/*.vg');
    const restart = () => {
        pending = pending.then(async () => {
            await stop();
            const config = workspace.getConfiguration('vg');
            const command = config.get('executable');
            if (!workspace.isTrusted || !command) return;

            // Executable servers default to stdio. An explicit transport adds a --stdio argument.
            const {LanguageClient} = require('vscode-languageclient/node');
            client = new LanguageClient('vg', 'VG', {command, args: ['lsp']}, {
                documentSelector: [{scheme: 'file', language: 'vg'}],
                synchronize: {fileEvents: watcher},
                initializationOptions: {
                    entries: config.get('entries'), entry: config.get('entry'),
                    target: config.get('target'), exports: config.get('exports'),
                    native: config.get('native'), hosts: config.get('hosts')
                }
            });
            client.registerFeature(nativeSources(client));
            await client.start();
        }).catch(error => { window.showErrorMessage('Cannot start VG language support. ' + error.message); });
        return pending;
    };

    context.subscriptions.push(watcher, workspace.onDidGrantWorkspaceTrust(restart),
        workspace.onDidChangeConfiguration(event => {
            if (event.affectsConfiguration('vg')) return restart();
        }));
    return restart();
};

exports.deactivate = () => pending.then(stop);
