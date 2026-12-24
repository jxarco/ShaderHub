import { Blocks, FileCode, FolderOpen, Image, Info, type LucideIcon } from 'lucide-react';
import { useEffect, useId, useMemo, useRef, useState, type DragEvent, type ReactNode } from 'react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { forgetSpareImages, saveImage } from '@/data/images';
import { BUILTIN_IMAGES, type Language } from '@/format/project';
import { ACCEPTED, type UnityFile } from '@/format/unity/accepted';
import { createLibrary, importGraph, mainGraphs, matchImages, noFiles, readFiles, standIn, type GraphFile, type Imported, type TextureUse, type UnityFiles } from '@/format/unity';
import { useOpenProject } from '@/hooks/use-open-project';
import { cn } from '@/lib/utils';
import { chosenFiles, droppedFiles } from './dropped-files';
import { ExampleCards } from './example-cards';

interface Props {
    language: Language;
    /** Files that were dropped to open this. */
    initial: UnityFile[];
    onClose: () => void;
}

type Attempt = { result: Imported; error: null } | { result: null; error: string };

/** Brings a graph of Unity as a shader. Without anything missing, it opens right away. */
export function UnityImport({ language, initial, onClose }: Props) {
    const [files, setFiles] = useState<UnityFiles>(noFiles);
    const [chosen, setChosen] = useState<string | null>(null);
    const [reading, setReading] = useState(initial.length > 0);
    const [empty, setEmpty] = useState(false);
    const openProject = useOpenProject();
    const latest = useRef(files);

    const options = useMemo(() => mainGraphs(files), [files]);
    const graph = options.find(({ path }) => path === chosen) ?? options[0];
    const attempt = useMemo(() => (graph ? tryImport(graph, files, language) : null), [graph, files, language]);

    const open = async (graph: GraphFile, from: UnityFiles) => {
        const { result } = tryImport(graph, from, language);
        if (!result) return;
        const matches = matchImages(result.textures, from.images);
        const assets = new Map<TextureUse, string>();
        try {
            if (matches.size) await forgetSpareImages();
            for (const [texture, image] of matches) assets.set(texture, await saveImage(image.name, image.data));
        } catch {
            toast.error('This browser is not letting ShaderHub save images', { description: 'The shader opens with other images instead.' });
        }
        // The textures come in the same order every time
        const picture = (texture: TextureUse) => {
            const [known, image] = [...matches].find(([{ name }]) => name === texture.name) ?? [];
            const asset = known && assets.get(known);
            return asset && image ? { asset, colors: image.settings?.colors ?? !isDataName(texture, image.name), wrap: image.settings?.wrap, filter: image.settings?.filter } : null;
        };
        openProject(importGraph({ graph: graph.graph, name: graph.name, language, library: createLibrary(from), picture }).project);
    };

    const add = async (added: UnityFile[]) => {
        if (!added.length) return setEmpty(true);
        setEmpty(false);
        setReading(true);
        const next = await readFiles(added, latest.current);
        latest.current = next;
        setFiles(next);
        setReading(false);
        const graphs = mainGraphs(next);
        if (graphs.length !== 1 || next.problems.length) return;
        const { result } = tryImport(graphs[0], next, language);
        if (result && !result.notices.length && matchImages(result.textures, next.images).size === result.textures.length) await open(graphs[0], next);
    };

    const started = useRef(false);
    useEffect(() => {
        if (started.current || !initial.length) return;
        started.current = true;
        void add(initial);
    });

    return (
        <Dialog open onOpenChange={(open) => !open && onClose()}>
            <DialogContent className="flex max-h-[calc(100dvh-2rem)] flex-col gap-5 p-5 sm:max-w-2xl">
                <DialogHeader>
                    <DialogTitle>{graph ? graph.name : 'Import a Unity Shader Graph'}</DialogTitle>
                    <DialogDescription>
                        {graph
                            ? `It will open in ${language === 'wgsl' ? 'WGSL' : 'GLSL'}, with its properties as controls.`
                            : 'Graphs from Unity 2018 to Unity 6 work. Nothing is uploaded: the files stay in this browser.'}
                    </DialogDescription>
                </DialogHeader>
                <div className="-mx-1 grid min-h-0 content-start gap-5 overflow-y-auto px-1 pb-1">
                    {options.length > 1 && <GraphSelect options={options} value={graph.path} onChange={setChosen} />}
                    {attempt?.error && (
                        <p role="alert" className="text-destructive">
                            {attempt.error}
                        </p>
                    )}
                    {files.problems.length > 0 && (
                        <ul role="alert" className="grid gap-1.5">
                            {files.problems.map(({ name, message }) => (
                                <li key={name}>
                                    <span className="font-medium break-all">{name}</span> <span className="text-muted-foreground">{message}</span>
                                </li>
                            ))}
                        </ul>
                    )}
                    {attempt?.result && <Missing result={attempt.result} files={files} />}
                    <DropZone small={Boolean(graph)} busy={reading} onFiles={(added) => void add(added)} />
                    {empty && (
                        <p role="alert" className="text-destructive">
                            There is nothing from Unity in there. Look for a .shadergraph, or for a .unitypackage.
                        </p>
                    )}
                    {!graph && <ExampleCards language={language} />}
                </div>
                {graph && (
                    <div className="flex flex-wrap justify-end gap-2">
                        <Button variant="outline" onClick={onClose}>
                            Cancel
                        </Button>
                        <Button disabled={!attempt?.result || reading} onClick={() => void open(graph, files)}>
                            Open shader
                        </Button>
                    </div>
                )}
            </DialogContent>
        </Dialog>
    );
}

/** Without the settings of Unity, the name is what says that an image has numbers and not colors. */
const isDataName = ({ label, normal }: TextureUse, name: string) => normal || /normal|bump|noise|mask|metal|smooth|rough|occlusion|height|displace|flow/i.test(`${label} ${name}`);

function tryImport(graph: GraphFile, files: UnityFiles, language: Language): Attempt {
    try {
        return { result: importGraph({ graph: graph.graph, name: graph.name, language, library: createLibrary(files), picture: () => null }), error: null };
    } catch (error) {
        console.error(error);
        return { result: null, error: 'This graph has something that ShaderHub cannot translate yet.' };
    }
}

function GraphSelect({ options, value, onChange }: { options: GraphFile[]; value: string; onChange: (path: string) => void }) {
    const id = useId();
    return (
        <div className="grid gap-2">
            <Label htmlFor={id}>Graph to open</Label>
            <Select value={value} onValueChange={onChange}>
                <SelectTrigger id={id} className="w-full">
                    <SelectValue />
                </SelectTrigger>
                <SelectContent position="popper" className="max-h-80">
                    {options.map(({ path, name }) => (
                        <SelectItem key={path} value={path}>
                            {name}
                        </SelectItem>
                    ))}
                </SelectContent>
            </Select>
        </div>
    );
}

/** What did not come with the graph, and what happens without it. */
function Missing({ result: { notices, textures }, files }: { result: Imported; files: UnityFiles }) {
    const matches = matchImages(textures, files.images);
    const images = textures.filter((texture) => !matches.has(texture));
    const of = (kind: string) => notices.filter((notice) => notice.kind === kind).map(({ name }) => name);
    const [subgraphs, functions, nodes, notes] = ['subgraph', 'function', 'node', 'note'].map(of);
    if (!images.length && !notices.length) return <p className="text-muted-foreground">Everything it needs is here.</p>;
    return (
        <ul className="grid gap-4">
            {subgraphs.length > 0 && (
                <Row Icon={Blocks} title={subgraphs.length === 1 ? 'A subgraph is missing' : `${subgraphs.length} subgraphs are missing`} names={subgraphs}>
                    {subgraphs.length === 1 ? 'Add its .shadersubgraph file. Without it, values go through as they are.' : 'Add their .shadersubgraph files. Without them, values go through as they are.'}
                </Row>
            )}
            {functions.length > 0 && (
                <Row Icon={FileCode} title={functions.length === 1 ? 'A function is missing, or uses something only Unity has' : `${functions.length} functions are missing, or use something only Unity has`} names={functions}>
                    If it comes from an .hlsl file, add that one too.
                </Row>
            )}
            {images.length > 0 && (
                <Row Icon={Image} title={images.length === 1 ? 'An image is missing' : `${images.length} images are missing`} names={images.map((texture) => `${texture.label} (${BUILTIN_IMAGES[standIn(texture)].toLowerCase()} instead)`)}>
                    {images.length === 1 ? 'Add it here, or choose another one later in Channels.' : 'Add them here, or choose others later in Channels.'}
                </Row>
            )}
            {nodes.length > 0 && (
                <Row Icon={Info} title="Some nodes do not work here" names={nodes}>
                    They let their first value through.
                </Row>
            )}
            {notes.map((note) => (
                <Row key={note} Icon={Info} title={note} names={[]} />
            ))}
        </ul>
    );
}

function Row({ Icon, title, names, children }: { Icon: LucideIcon; title: string; names: string[]; children?: ReactNode }) {
    return (
        <li className="flex items-start gap-3">
            <Icon aria-hidden className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
            <div className="min-w-0">
                <p className="font-medium">{title}</p>
                {names.length > 0 && <p className="wrap-break-word">{names.join(', ')}</p>}
                {children && <p className="text-muted-foreground">{children}</p>}
            </div>
        </li>
    );
}

function DropZone({ small, busy, onFiles }: { small: boolean; busy: boolean; onFiles: (files: UnityFile[]) => void }) {
    const [over, setOver] = useState(false);
    const file = useRef<HTMLInputElement>(null);
    const folder = useRef<HTMLInputElement>(null);
    const drop = (event: DragEvent) => {
        event.preventDefault();
        event.stopPropagation();
        setOver(false);
        void droppedFiles(event.dataTransfer).then(onFiles);
    };
    return (
        <div
            onDragOver={(event) => {
                event.preventDefault();
                setOver(true);
            }}
            onDragLeave={() => setOver(false)}
            onDrop={drop}
            className={cn('grid justify-items-center gap-3 rounded-xl border border-dashed p-5 text-center', !small && 'py-10', over && 'border-foreground bg-secondary')}
        >
            <p role="status" className="text-muted-foreground">
                {busy ? 'Reading the files' : small ? 'Drop more files here' : 'Drop a .shadergraph here, alone or with its folder, or a .unitypackage'}
            </p>
            <div className="flex flex-wrap justify-center gap-2">
                <Button variant="outline" size="sm" onClick={() => file.current?.click()}>
                    <FileCode /> Choose files
                </Button>
                <Button variant="outline" size="sm" onClick={() => folder.current?.click()}>
                    <FolderOpen /> Choose a folder
                </Button>
            </div>
            <input ref={file} type="file" multiple hidden accept={ACCEPTED} aria-label="Files" onChange={(event) => onFiles(chosenFiles(event.target.files))} />
            {/* React does not know this attribute, but browsers do */}
            <input ref={folder} type="file" hidden aria-label="Folder" {...{ webkitdirectory: '' }} onChange={(event) => onFiles(chosenFiles(event.target.files))} />
        </div>
    );
}
