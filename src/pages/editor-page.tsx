import { Check, CircleAlert, Eye } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useParams } from 'react-router';
import { toast } from 'sonner';
import { ThemeToggle } from '@/components/theme-toggle';
import { Button } from '@/components/ui/button';
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from '@/components/ui/resizable';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Toggle } from '@/components/ui/toggle';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import { loadProject, saveThumbnail } from '@/data/local-projects';
import { Channels } from '@/editor/channels';
import { CodeEditor } from '@/editor/code-editor';
import { PassTabs } from '@/editor/pass-tabs';
import { Preview } from '@/editor/preview';
import type { Engine } from '@/engine/engine';
import type { InspectTarget } from '@/engine/inspect';
import type { Diagnostic } from '@/engine/types';
import { addPass, isDrawable, MODELS, nextPassName, outputPass, removePass, restorePass, updatePass, type ModelName, type Pass, type PassType, type Project } from '@/format/project';
import { createPass } from '@/format/templates';
import { useLocalProject } from '@/hooks/use-local-project';
import { useMediaQuery } from '@/hooks/use-media-query';
import { cn } from '@/lib/utils';

const THUMBNAIL_DELAY = 1500;
const INSPECT_SHORTCUT = /Mac|iPhone|iPad/.test(navigator.userAgent) ? '⌘I' : 'Ctrl+I';

export function EditorPage() {
    const { id = '' } = useParams();
    const project = useMemo(() => loadProject(id), [id]);
    if (!project) {
        return (
            <main className="grid min-h-dvh place-content-center justify-items-center gap-4 p-6 text-center">
                <title>Shader not found - ShaderHub</title>
                <div>
                    <h1 className="text-xl font-semibold">This shader is not on this device</h1>
                    <p className="mt-1 text-muted-foreground">For now, shaders are only saved in the browser that created them.</p>
                </div>
                <Button asChild>
                    <Link to="/new">Start a new shader</Link>
                </Button>
            </main>
        );
    }
    return <Editor key={project.id} initial={project} />;
}

function Editor({ initial }: { initial: Project }) {
    const { project, update, saved } = useLocalProject(initial);
    const [selectedId, setSelectedId] = useState(() => (project.passes.find(isDrawable) ?? project.passes[0]).id);
    const [viewPass, setViewPass] = useState(false);
    const [diagnostics, setDiagnostics] = useState<Diagnostic[]>([]);
    const [engine, setEngine] = useState<Engine | null>(null);
    const [cursor, setCursor] = useState({ line: 1, column: 1 });
    const [inspecting, setInspecting] = useState(false);
    const [inspectTarget, setInspectTarget] = useState<InspectTarget | null>(null);
    const wide = useMediaQuery('(min-width: 900px)');
    /** Narrow screens show the code or the channels, not both. */
    const [showChannels, setShowChannels] = useState(false);

    const selected = project.passes.find((pass) => pass.id === selectedId) ?? project.passes[0];
    const canViewPass = isDrawable(selected) && selected.id !== outputPass(project)?.id;

    useEffect(() => {
        // Keep the last good picture while the code has errors
        if (!engine || diagnostics.length) return;
        const timer = setTimeout(() => {
            const canvas = document.createElement('canvas');
            canvas.width = 480;
            canvas.height = 270;
            engine.capture(canvas);
            saveThumbnail(project.id, canvas.toDataURL('image/jpeg', 0.8));
        }, THUMBNAIL_DELAY);
        return () => clearTimeout(timer);
    }, [engine, project, diagnostics]);

    const toggleInspecting = useCallback((on?: boolean) => setInspecting((current) => on ?? !current), []);

    // The target belongs to one visit: starting again waits for a new one
    useEffect(() => {
        if (!inspecting) return;
        const stop = (event: KeyboardEvent) => {
            // The editor and the menus use Escape first
            if (event.key === 'Escape' && !event.defaultPrevented) setInspecting(false);
        };
        window.addEventListener('keydown', stop);
        return () => {
            window.removeEventListener('keydown', stop);
            setInspectTarget(null);
        };
    }, [inspecting]);

    const changeCode = useCallback((passId: string, code: string) => update((current) => updatePass(current, passId, { code })), [update]);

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

    const errors = diagnostics.length;
    const firstError = diagnostics[0];

    const channels = isDrawable(selected) && (
        <Channels project={project} pass={selected} onChange={(channels) => update((current) => updatePass(current, selected.id, { channels }))} />
    );

    const preview = (
        <div className="flex h-full min-h-0 flex-col">
            <Preview
                project={project}
                viewedPassId={viewPass && canViewPass ? selected.id : null}
                inspecting={inspecting}
                inspectTarget={inspectTarget && project.passes.some((pass) => pass.id === inspectTarget.passId) ? inspectTarget : null}
                onStopInspecting={() => setInspecting(false)}
                onDiagnostics={setDiagnostics}
                onEngine={setEngine}
            />
            {wide && channels}
        </div>
    );

    const code = (
        <section aria-label="Code" className="flex h-full min-h-0 flex-col bg-card">
            <PassTabs project={project} selectedId={selected.id} diagnostics={diagnostics} engine={engine} onSelect={setSelectedId} onAdd={add} onRemove={remove} />
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b px-3.5 py-2 text-sm text-muted-foreground">
                {!wide && channels && (
                    <ToggleGroup
                        type="single"
                        variant="outline"
                        size="sm"
                        spacing={0}
                        aria-label="Panel"
                        value={showChannels ? 'channels' : 'code'}
                        onValueChange={(value) => value && setShowChannels(value === 'channels')}
                    >
                        <ToggleGroupItem value="code">Code</ToggleGroupItem>
                        <ToggleGroupItem value="channels">Channels</ToggleGroupItem>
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
                <Toggle size="sm" variant="outline" className="ml-auto data-[state=on]:border-inspect data-[state=on]:text-inspect" pressed={inspecting} onPressedChange={toggleInspecting} title={`Inspect the name under the cursor (${INSPECT_SHORTCUT} or Alt + click)`}>
                    <Eye /> Inspect
                </Toggle>
            </div>
            {!wide && showChannels && channels}
            {/* Hidden, not removed: the editor keeps its cursor and undo history */}
            <div className={cn('min-h-0 flex-1', !wide && showChannels && channels && 'invisible')}>
                <CodeEditor
                    pass={selected}
                    language={project.language}
                    diagnostics={diagnostics}
                    inspecting={inspecting}
                    onChange={changeCode}
                    onCursor={setCursor}
                    onInspect={setInspectTarget}
                    onToggleInspecting={toggleInspecting}
                />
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
                <span className="font-mono tabular-nums">
                    Ln {cursor.line}, Col {cursor.column}
                </span>
            </footer>
        </section>
    );

    return (
        <div className="flex h-dvh flex-col">
            <title>{`${project.name || 'Untitled shader'} - ShaderHub`}</title>
            <header className="flex items-center gap-3 border-b px-3.5 py-2">
                <Link to="/" aria-label="ShaderHub home" className="shrink-0">
                    <img src="/favicon.png" alt="" className="size-7" />
                </Link>
                <h1 className="min-w-0">
                    <input
                        aria-label="Shader name"
                        value={project.name}
                        maxLength={64}
                        onChange={(event) => update((current) => ({ ...current, name: event.target.value }))}
                        className="field-sizing-content max-w-full min-w-24 rounded-md px-1.5 py-1 text-sm font-semibold outline-none hover:bg-secondary focus-visible:bg-secondary focus-visible:ring-2 focus-visible:ring-ring/50"
                    />
                </h1>
                <span className="rounded-md border px-1.5 py-0.5 font-mono text-xs text-muted-foreground uppercase">{project.language}</span>
                <span className="hidden text-xs text-muted-foreground sm:inline">{saved ? 'Saved on this device' : 'Could not be saved in this browser'}</span>
                <div className="ml-auto">
                    <ThemeToggle />
                </div>
            </header>
            <main className="min-h-0 flex-1">
                <ResizablePanelGroup key={wide ? 'wide' : 'narrow'} orientation={wide ? 'horizontal' : 'vertical'}>
                    <ResizablePanel defaultSize={wide ? '48%' : '45%'} minSize="25%">
                        {preview}
                    </ResizablePanel>
                    <ResizableHandle withHandle />
                    <ResizablePanel minSize="25%">{code}</ResizablePanel>
                </ResizablePanelGroup>
            </main>
        </div>
    );
}
