import { BookmarkPlus, Check, CircleAlert, Eye, Library, Lock } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router';
import { toast } from 'sonner';
import { AccountMenu } from '@/components/account-menu';
import { SettingsDialog } from '@/components/settings-dialog';
import { Button } from '@/components/ui/button';
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from '@/components/ui/resizable';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Toggle } from '@/components/ui/toggle';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import type { User } from '@/data/account';
import { openCommunityShader, type CommunityShader, type OpenedShader } from '@/data/community';
import { recordView } from '@/data/interactions';
import { loadProject, saveThumbnail } from '@/data/local-projects';
import { findOwnShader, openOwnShader } from '@/data/own-shaders';
import { useSettings } from '@/data/settings';
import { Channels } from '@/editor/channels';
import { CodeEditor, type CodeEditorHandle } from '@/editor/code-editor';
import { LikeButton } from '@/editor/like-button';
import { PassTabs } from '@/editor/pass-tabs';
import { SaveControls } from '@/editor/save-controls';
import { ShaderDetails } from '@/editor/shader-details';
import { ShaderSettings } from '@/editor/shader-settings';
import { ShareDialog } from '@/editor/share-dialog';
import { Preview } from '@/editor/preview';
import { Uniforms } from '@/editor/uniforms';
import { useInspecting } from '@/editor/use-inspecting';
import type { Engine } from '@/engine/engine';
import type { Diagnostic } from '@/engine/types';
import type { Edit } from '@/format/declarations';
import { addPass, DEFAULT_VOLUME_SIZE, isDrawable, MODELS, nextPassName, outputPass, removePass, restorePass, updatePass, VOLUME_SIZES, type ModelName, type Origin, type Pass, type PassType, type Project, type VolumeSize } from '@/format/project';
import { createPass } from '@/format/templates';
import { useLocalProject } from '@/hooks/use-local-project';
import { useMediaQuery } from '@/hooks/use-media-query';
import { useSession } from '@/hooks/use-session';
import { cn } from '@/lib/utils';
import { SearchButton } from '@/search/search-button';
import { collect, insertion, readDefinitions } from '@/snippets/definitions';
import { definitionsOf, fullLibrary, snippetFrom, type LocalSnippet } from '@/snippets/local-snippets';
import { SaveSnippetDialog } from '@/snippets/save-snippet-dialog';
import { SnippetPanel } from '@/snippets/snippet-panel';

const THUMBNAIL_DELAY = 1500;

function takePicture(engine: Engine): HTMLCanvasElement {
    const canvas = document.createElement('canvas');
    canvas.width = 480;
    canvas.height = 270;
    engine.capture(canvas);
    return canvas;
}
const INSPECT_SHORTCUT = /Mac|iPhone|iPad/.test(navigator.userAgent) ? '⌘I' : 'Ctrl+I';

export function EditorPage() {
    const { id = '' } = useParams();
    // A copy changes its address without the router, so going back to the original can be the same place for it
    const { key } = useLocation();
    const [attempt, setAttempt] = useState(0);
    return <OpenedEditor key={`${id} ${key} ${attempt}`} id={id} onAgain={() => setAttempt(attempt + 1)} />;
}

function OpenedEditor({ id, onAgain }: { id: string; onAgain: () => void }) {
    const [project] = useState(() => loadProject(id));
    return project ? <Editor initial={project} onAgain={onAgain} /> : <AccountEditor id={id} onAgain={onAgain} />;
}

/** The shaders of whoever is signed in are changed in place, and the ones of the rest of the community are copied. */
async function openShader(id: string, user: User | null): Promise<OpenedShader | null> {
    if (!user) return openCommunityShader(id);
    // Without an answer about the account, it can still be a public one
    const [own, shared] = await Promise.allSettled([openOwnShader(user, id), openCommunityShader(id)]);
    if (own.status === 'fulfilled' && own.value) return own.value;
    if (shared.status === 'fulfilled' && (shared.value || own.status === 'fulfilled')) return shared.value;
    throw shared.status === 'rejected' ? shared.reason : (own as PromiseRejectedResult).reason;
}

/** A shader that is not in this browser: it can still be in an account. */
function AccountEditor({ id, onAgain }: { id: string; onAgain: () => void }) {
    const { status, user } = useSession();
    const found = useRef(false);
    const [opened, setOpened] = useState<OpenedShader | 'loading' | 'failed' | null>('loading');
    const [attempt, setAttempt] = useState(0);
    useEffect(() => {
        // Signing in while it is open does not start it again
        if (status === 'checking' || found.current) return;
        let stale = false;
        openShader(id, user).then(
            (result) => {
                if (stale) return;
                found.current = result !== null;
                if (result && !result.own) recordView(result.shader.id);
                setOpened(result);
            },
            () => !stale && setOpened('failed')
        );
        return () => {
            stale = true;
        };
    }, [id, attempt, status, user]);

    if (opened === 'loading') {
        return (
            <main aria-busy="true" className="grid min-h-dvh place-content-center text-muted-foreground">
                <title>ShaderHub</title>
                <p role="status">Opening the shader</p>
            </main>
        );
    }
    if (opened && opened !== 'failed') return <Editor initial={opened.project} opened={opened} onAgain={onAgain} />;
    return (
        <main className="grid min-h-dvh place-content-center justify-items-center gap-4 p-6 text-center">
            <title>{opened ? 'Could not open the shader - ShaderHub' : 'Shader not found - ShaderHub'}</title>
            <div>
                <h1 className="text-xl font-semibold">{opened ? 'This shader could not be opened' : 'There is no shader here'}</h1>
                <p className="mt-1 max-w-md text-muted-foreground">
                    {opened ? 'Check your connection, or try again in a moment.' : 'It may be private or deleted, or it may only be saved in the browser that created it.'}
                </p>
            </div>
            <div className="flex flex-wrap justify-center gap-2">
                {opened && (
                    <Button
                        onClick={() => {
                            setOpened('loading');
                            setAttempt(attempt + 1);
                        }}
                    >
                        Try again
                    </Button>
                )}
                <Button asChild variant={opened ? 'outline' : 'default'}>
                    <Link to="/explore">Explore shaders</Link>
                </Button>
            </div>
        </main>
    );
}

interface EditorProps {
    initial: Project;
    /** Nothing when it comes from this browser. */
    opened?: OpenedShader;
    /** Opens it again from the start. */
    onAgain: () => void;
}

function Editor({ initial, opened, onAgain }: EditorProps) {
    const inAccount = opened?.own ?? false;
    const origin = useMemo<Origin | undefined>(() => (opened && !opened.own ? { id: initial.id, name: opened.shader.name, author: opened.shader.author.name } : undefined), [initial, opened]);
    const { project, update, settle, rename, drop, saved, own, changed } = useLocalProject(initial, { origin, inAccount });
    const { user } = useSession();
    const navigate = useNavigate();
    /** Saving can end after leaving, when the address is already the one of another page. */
    const open = useRef(true);
    useEffect(() => {
        open.current = true;
        return () => {
            open.current = false;
        };
    }, []);
    /** What the account of its author has. */
    const [shader, setShader] = useState<CommunityShader | null>(opened?.own ? opened.shader : null);
    const [selectedId, setSelectedId] = useState(() => (project.passes.find(isDrawable) ?? project.passes[0]).id);
    const [viewPass, setViewPass] = useState(false);
    /** The details of the shader, not its code. */
    const [editing, setEditing] = useState(false);
    const [diagnostics, setDiagnostics] = useState<Diagnostic[]>([]);
    const [engine, setEngine] = useState<Engine | null>(null);
    const [cursor, setCursor] = useState({ line: 1, column: 1, selected: false });
    const { inspecting, toggle: toggleInspecting, target: inspectTarget, setTarget: setInspectTarget } = useInspecting();
    const wide = useMediaQuery('(min-width: 900px)');
    const { previewSide } = useSettings();
    /** Narrow screens show the code or its inputs, not both. */
    const [showInputs, setShowInputs] = useState(false);
    const [snippets, setSnippets] = useState(false);
    /** The code to save as a snippet, while its dialog is open. */
    const [draft, setDraft] = useState<ReturnType<typeof snippetFrom> | null>(null);

    const selected = project.passes.find((pass) => pass.id === selectedId) ?? project.passes[0];
    const canViewPass = isDrawable(selected) && selected.id !== outputPass(project)?.id;

    // The copy gets its own address. The router would start the editor again, and lose the cursor and the undo history
    useEffect(() => {
        if (!opened || inAccount || !own || project.base) return;
        history.replaceState(history.state, '', `/shader/${project.id}`);
        toast('This is now your own copy', { description: `It is saved in this browser. The one by ${opened.shader.author.name} stays as it was.` });
    }, [opened, inAccount, own, project.id, project.base]);

    // A draft of a shader that is in the account
    const missing = project.base && !shader ? project.id : null;
    useEffect(() => {
        if (!user || !missing) return;
        let stale = false;
        findOwnShader(user, missing).then(
            (found) => !stale && setShader(found),
            () => {}
        );
        return () => {
            stale = true;
        };
    }, [user, missing]);

    useEffect(() => {
        // Keep the last good picture while the code has errors
        if (!own || !changed || !engine || diagnostics.length) return;
        const timer = setTimeout(() => saveThumbnail(project.id, takePicture(engine).toDataURL('image/jpeg', 0.8)), THUMBNAIL_DELAY);
        return () => clearTimeout(timer);
    }, [own, changed, engine, project, diagnostics]);

    const changeCode = useCallback((passId: string, code: string) => update((current) => updatePass(current, passId, { code })), [update]);

    const editor = useRef<CodeEditorHandle>(null);
    const editCode = (passId: string, change: (code: string) => Edit | null) => {
        if (editor.current?.edit(passId, change)) return;
        update((current) => {
            const pass = current.passes.find(({ id }) => id === passId);
            const edit = pass && change(pass.code);
            return edit ? updatePass(current, passId, { code: pass.code.slice(0, edit.from) + edit.insert + pass.code.slice(edit.to) }) : current;
        });
    };
    const reveal = (passId: string, from: number, to: number) => {
        setSelectedId(passId);
        setShowInputs(false);
        // Once that pass is in the editor
        requestAnimationFrame(() => editor.current?.reveal(from, to));
    };

    const add = (type: PassType) => {
        const pass = createPass(type, nextPassName(project, type), project.language);
        update((current) => addPass(current, pass));
        setSelectedId(pass.id);
    };

    const remove = (pass: Pass) => {
        const before = project;
        update((current) => removePass(current, pass.id));
        setSelectedId((project.passes.find((other) => other.id !== pass.id && isDrawable(other)) ?? project.passes[0]).id);
        toast(`${pass.name} removed`, {
            action: {
                label: 'Undo',
                onClick: () => {
                    update((current) => restorePass(current, before, pass.id));
                    setSelectedId(pass.id);
                }
            }
        });
    };

    const { language } = project;
    const common = project.passes.find(({ type }) => type === 'common');
    const commonCode = selected === common ? undefined : common?.code;
    const present = useMemo(() => new Set(commonCode ? readDefinitions(commonCode, language).map(({ name }) => name) : []), [commonCode, language]);
    const defined = useMemo(() => (snippets ? new Set([...present, ...readDefinitions(selected.code, language).map(({ name }) => name)]) : present), [snippets, present, selected.code, language]);

    const insertNames = (names: string[]) => editor.current?.insert((code, cursor) => insertion(code, cursor, collect(names, fullLibrary(language), defined), language));
    const insertLocal = (snippet: LocalSnippet) => {
        const names = definitionsOf(snippet).map(({ name }) => name);
        if (names.length) {
            if (names.every((name) => defined.has(name))) toast(`${snippet.name} is already in this shader`);
            else insertNames(names);
            return;
        }
        // Loose lines go where the cursor is, with its indentation
        editor.current?.insert((code, cursor) => {
            const indent = /^[ \t]*/.exec(code.slice(code.lastIndexOf('\n', cursor - 1) + 1, cursor))![0];
            return { from: cursor, to: cursor, insert: snippet.code.replace(/\n(?=.)/g, `\n${indent}`) };
        });
    };
    const saveSelection = () => {
        const code = editor.current?.selected() ?? '';
        if (code.trim()) setDraft(snippetFrom(code, [selected, ...(common ? [common] : [])].flatMap((pass) => readDefinitions(pass.code, language)), language));
    };

    const errors = diagnostics.length;
    const firstError = diagnostics[0];

    const inputs = isDrawable(selected) && (
        <div className="min-h-0 overflow-y-auto">
            <Channels project={project} pass={selected} engine={engine} onChange={(channels) => update((current) => updatePass(current, selected.id, { channels }))} />
            <Uniforms
                key={selected.id}
                pass={selected}
                common={common}
                language={project.language}
                engine={engine}
                onEdit={editCode}
                onReveal={reveal}
                onChange={(change) => update((current) => updatePass(current, selected.id, { uniforms: change(current.passes.find(({ id }) => id === selected.id)?.uniforms ?? []) }))}
            />
        </div>
    );

    const preview = (
        <div className="flex h-full min-h-0 flex-col">
            <Preview
                project={project}
                engine={engine}
                viewedPassId={viewPass && canViewPass ? selected.id : null}
                broken={diagnostics.length > 0}
                inspecting={inspecting}
                inspectTarget={inspectTarget && project.passes.some((pass) => pass.id === inspectTarget.passId) ? inspectTarget : null}
                onStopInspecting={() => toggleInspecting(false)}
                onDiagnostics={setDiagnostics}
                onEngine={setEngine}
                actions={(size) => (
                    <>
                        <ShaderSettings
                            aspect={project.aspect}
                            size={size}
                            shader={own ? shader : null}
                            onAspect={(aspect) => update((current) => ({ ...current, aspect }))}
                            onDetails={() => setEditing(true)}
                        />
                        <ShareDialog project={project} shader={own ? shader : (opened?.shader ?? null)} changed={own && changed} />
                    </>
                )}
            />
            {wide && inputs && <div className="flex max-h-[45%] min-h-0 shrink-0 flex-col">{inputs}</div>}
        </div>
    );

    const code = (
        <section aria-label="Code" className="flex h-full min-h-0 flex-col bg-card">
            <PassTabs project={project} selectedId={selected.id} diagnostics={diagnostics} engine={engine} onSelect={setSelectedId} onAdd={add} onRemove={remove} />
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b px-3.5 py-2 text-sm text-muted-foreground empty:hidden">
                {!wide && inputs && (
                    <ToggleGroup
                        type="single"
                        variant="outline"
                        size="sm"
                        spacing={0}
                        aria-label="Panel"
                        value={showInputs ? 'inputs' : 'code'}
                        onValueChange={(value) => value && setShowInputs(value === 'inputs')}
                    >
                        <ToggleGroupItem value="code">Code</ToggleGroupItem>
                        <ToggleGroupItem value="inputs">Inputs</ToggleGroupItem>
                    </ToggleGroup>
                )}
                {selected.type === 'mesh' && (
                    <div className="flex items-center gap-2">
                        <label htmlFor="model">Model</label>
                        <Select value={selected.model} onValueChange={(model) => update((current) => updatePass(current, selected.id, { model: model as ModelName }))}>
                            <SelectTrigger id="model" size="sm" className="capitalize text-foreground">
                                <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                                {MODELS.map((model) => (
                                    <SelectItem key={model} value={model} className="capitalize">
                                        {model}
                                    </SelectItem>
                                ))}
                            </SelectContent>
                        </Select>
                    </div>
                )}
                {selected.type === 'volume' && (
                    <div className="flex items-center gap-2">
                        <label htmlFor="volume-size">Size</label>
                        <Select value={String(selected.size ?? DEFAULT_VOLUME_SIZE)} onValueChange={(size) => update((current) => updatePass(current, selected.id, { size: Number(size) as VolumeSize }))}>
                            <SelectTrigger id="volume-size" size="sm" className="text-foreground tabular-nums">
                                <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                                {VOLUME_SIZES.map((size) => (
                                    <SelectItem key={size} value={String(size)} className="tabular-nums">
                                        {size} × {size} × {size}
                                    </SelectItem>
                                ))}
                            </SelectContent>
                        </Select>
                    </div>
                )}
                {canViewPass && (
                    <div className="flex items-center gap-2">
                        <span id="preview-label">Preview</span>
                        <ToggleGroup
                            type="single"
                            variant="outline"
                            size="sm"
                            spacing={0}
                            aria-labelledby="preview-label"
                            value={viewPass ? 'pass' : 'result'}
                            onValueChange={(value) => value && setViewPass(value === 'pass')}
                        >
                            <ToggleGroupItem value="result">Final result</ToggleGroupItem>
                            <ToggleGroupItem value="pass">Only {selected.name}</ToggleGroupItem>
                        </ToggleGroup>
                    </div>
                )}
                <div className="ml-auto flex gap-2">
                    <Toggle size="sm" variant="outline" pressed={snippets} onPressedChange={setSnippets}>
                        <Library /> Snippets
                    </Toggle>
                    <Toggle size="sm" variant="outline" className="data-[state=on]:border-inspect data-[state=on]:text-inspect" pressed={inspecting} onPressedChange={toggleInspecting} title={`Inspect the name under the cursor (${INSPECT_SHORTCUT} or Alt + click)`}>
                        <Eye /> Inspect
                    </Toggle>
                </div>
            </div>
            {/* Hidden, not removed: the editor keeps its cursor and undo history */}
            <div className="@container relative flex min-h-0 flex-1">
                {!wide && showInputs && inputs && <div className="absolute inset-0 z-10 overflow-y-auto bg-card">{inputs}</div>}
                <div className={cn('h-full min-w-0 flex-1', !wide && showInputs && inputs && 'invisible')}>
                    <CodeEditor
                        ref={editor}
                        pass={selected}
                        language={language}
                        diagnostics={diagnostics}
                        inspecting={inspecting}
                        present={present}
                        onChange={changeCode}
                        onCursor={setCursor}
                        onInspect={setInspectTarget}
                        onToggleInspecting={toggleInspecting}
                    />
                </div>
                {/* Next to the code when both fit, or else over it */}
                {snippets && (
                    <div className="absolute inset-0 z-20 @min-[640px]:static @min-[640px]:w-80 @min-[640px]:shrink-0 @min-[640px]:border-l">
                        <SnippetPanel language={language} defined={defined} onInsert={(name) => insertNames([name])} onInsertLocal={insertLocal} onClose={() => setSnippets(false)} />
                    </div>
                )}
            </div>
            <footer className="flex items-center gap-4 border-t px-3.5 py-2 text-xs text-muted-foreground">
                <p role="status" className="min-w-0 flex-1 truncate">
                    {errors ? (
                        <button type="button" className="flex max-w-full items-center gap-1.5 text-destructive" onClick={() => setSelectedId(firstError.passId)}>
                            <CircleAlert className="size-3.5 shrink-0" />
                            <span className="truncate">
                                {project.passes.find((pass) => pass.id === firstError.passId)?.name}, line {firstError.line}: {firstError.message}
                                {errors > 1 && ` (and ${errors - 1} more)`}
                            </span>
                        </button>
                    ) : (
                        engine && (
                            <span className="flex items-center gap-1.5 text-success">
                                <Check className="size-3.5" /> Compiled
                            </span>
                        )
                    )}
                </p>
                {cursor.selected && (
                    <button type="button" className="flex shrink-0 items-center gap-1.5 rounded-sm outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50" onClick={saveSelection}>
                        <BookmarkPlus className="size-3.5" /> Save as a snippet
                    </button>
                )}
                <span className="font-mono tabular-nums">
                    Ln {cursor.line}, Col {cursor.column}
                </span>
            </footer>
        </section>
    );

    // With their keys they can change sides without starting again
    const panels = [
        <ResizablePanel key="preview" id="preview" defaultSize={wide ? '48%' : '45%'} minSize="25%">
            {preview}
        </ResizablePanel>,
        <ResizableHandle key="handle" withHandle />,
        <ResizablePanel key="code" id="code" minSize="25%">
            {code}
        </ResizablePanel>
    ];

    return (
        <div className="flex h-dvh flex-col">
            <title>{`${project.name || 'Untitled shader'} - ShaderHub`}</title>
            <header className="flex items-center gap-1 border-b px-2.5 py-2 sm:gap-3 sm:px-3.5">
                <Link to="/" aria-label="ShaderHub home" className="shrink-0">
                    <img src="/favicon.png" alt="" className="size-7" />
                </Link>
                <h1 className="min-w-0">
                    <input
                        aria-label="Shader name"
                        value={project.name}
                        maxLength={64}
                        onChange={(event) => update((current) => ({ ...current, name: event.target.value }))}
                        className="field-sizing-content max-w-full min-w-14 rounded-md sm:min-w-24 px-1.5 py-1 text-sm font-semibold outline-none hover:bg-secondary focus-visible:bg-secondary focus-visible:ring-2 focus-visible:ring-ring/50"
                    />
                </h1>
                <span className="rounded-md border px-1.5 py-0.5 font-mono text-xs text-muted-foreground uppercase max-sm:hidden">{project.language}</span>
                {opened && !own && (
                    <>
                        <ShaderDetails shader={opened.shader} />
                        <LikeButton shader={opened.shader} />
                    </>
                )}
                {own && shader && <ShaderDetails shader={shader} own />}
                {own && shader && !shader.isPublic && <Lock role="img" aria-label="Private" className="size-3.5 shrink-0 text-muted-foreground" />}
                {project.origin && (
                    <Link to={`/shader/${project.origin.id}`} className="hidden min-w-0 truncate text-xs text-muted-foreground underline underline-offset-4 hover:text-foreground md:inline">
                        Copy of {project.origin.name} by {project.origin.author}
                    </Link>
                )}
                <span className="hidden shrink-0 text-xs text-muted-foreground sm:inline">
                    {!own ? 'Edit it to make your own copy' : !saved ? 'Could not be saved in this browser' : !project.base ? 'Only on this device' : changed && 'Unsaved changes'}
                </span>
                <div className="ml-auto flex shrink-0 items-center gap-1 sm:gap-2">
                    {own && (
                        <SaveControls
                            project={project}
                            changed={changed}
                            shader={shader}
                            takePicture={async () => (engine && !diagnostics.length ? new Promise<Blob | null>((resolve) => takePicture(engine).toBlob(resolve, 'image/png')) : null)}
                            editing={editing}
                            onEditing={setEditing}
                            onSaved={(sent, shader) => {
                                settle(sent, { id: shader.id, base: shader.fileId, name: shader.name });
                                setShader(shader);
                                if (open.current) history.replaceState(history.state, '', `/shader/${shader.id}`);
                            }}
                            onDetails={(shader) => {
                                rename(shader.name);
                                setShader(shader);
                            }}
                            onDiscard={() => {
                                drop();
                                // The address can be a newer one than what the router knows
                                void navigate(`/shader/${project.id}`, { replace: true });
                                onAgain();
                            }}
                            onDeleted={() => {
                                drop();
                                void navigate('/', { replace: true });
                            }}
                        />
                    )}
                    <SearchButton compact />
                    <SettingsDialog />
                    <AccountMenu />
                </div>
            </header>
            <main className="min-h-0 flex-1">
                <ResizablePanelGroup key={wide ? 'wide' : 'narrow'} orientation={wide ? 'horizontal' : 'vertical'}>
                    {wide && previewSide === 'right' ? panels.reverse() : panels}
                </ResizablePanelGroup>
            </main>
            <SaveSnippetDialog draft={draft} language={language} onClose={() => setDraft(null)} />
        </div>
    );
}
