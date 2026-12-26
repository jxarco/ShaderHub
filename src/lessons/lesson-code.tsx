import { CircleAlert, Eye } from 'lucide-react';
import { useImperativeHandle, useMemo, useRef, useState, type ReactNode, type Ref } from 'react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Toggle } from '@/components/ui/toggle';
import { CodeEditor, type CodeEditorHandle } from '@/editor/code-editor';
import type { useInspecting } from '@/editor/use-inspecting';
import type { LineValue } from '@/editor/values-extension';
import type { Diagnostic } from '@/engine/types';
import type { Edit } from '@/format/declarations';
import { createId, type Language, type Pass } from '@/format/project';
import { useOpenProject } from '@/hooks/use-open-project';
import { hiddenCode, lessonProject, READER_PASS, scenePass, type Scene } from './lesson';

export interface LessonCodeHandle {
    /** Changes the code as if someone wrote it, so it can be undone. */
    edit: (change: (code: string) => Edit | null) => void;
}

interface Props {
    ref?: Ref<LessonCodeHandle>;
    scene: Scene;
    language: Language;
    /** Identifies this code: each one keeps its own cursor and undo history. */
    id: string;
    code: string;
    /** Null goes back to the original. */
    onChange: (code: string | null) => void;
    changed: boolean;
    /** From the engine, which also sees the hidden code. */
    diagnostics: Diagnostic[];
    inspection: ReturnType<typeof useInspecting>;
    selection: { from: number; to: number } | null;
    values?: LineValue[] | null;
    /** The main action. */
    children?: ReactNode;
}

/** A code editor for the visible part of a lesson pass, with its actions. */
export function LessonCode({ ref, scene, language, id, code, onChange, changed, diagnostics, inspection, selection, values, children }: Props) {
    // The editor owns its text, so replacing it from outside needs a new one
    const [revision, setRevision] = useState(0);
    const editor = useRef<CodeEditorHandle>(null);
    const open = useOpenProject();
    const hidden = hiddenCode(scene, language);
    const hiddenLines = hidden.split('\n').length - 1;

    const passId = `${id}:${revision}`;
    const pass = useMemo<Pass>(() => ({ ...scenePass(scene, language, READER_PASS, ''), id: passId, code }), [scene, language, passId, code]);
    const visible = useMemo(
        () => diagnostics.filter((diagnostic) => diagnostic.passId === READER_PASS).map((diagnostic) => ({ ...diagnostic, passId, line: Math.max(1, diagnostic.line - hiddenLines) })),
        [diagnostics, passId, hiddenLines]
    );
    const error = visible[0];
    useImperativeHandle(ref, () => ({ edit: (change) => void editor.current?.edit(passId, change) }), [passId]);

    const replace = (next: string | null) => {
        onChange(next);
        setRevision((current) => current + 1);
    };
    const reset = () => {
        replace(null);
        toast('Code reset', { action: { label: 'Undo', onClick: () => replace(code) } });
    };
    const openInEditor = () => {
        const project = lessonProject(scene, language, code);
        open({ ...project, id: createId(), updatedAt: Date.now() }, { reuse: true });
    };

    return (
        <div className="flex min-w-0 flex-col">
            <div className="min-h-40 flex-1">
                <CodeEditor
                    ref={editor}
                    pass={pass}
                    language={language}
                    diagnostics={visible}
                    inspecting={inspection.inspecting}
                    selection={selection}
                    values={values}
                    onChange={(_, next) => onChange(next)}
                    onCursor={ignore}
                    onInspect={(target) => inspection.setTarget(target && { passId: READER_PASS, from: target.from + hidden.length, to: target.to + hidden.length })}
                    onToggleInspecting={inspection.toggle}
                />
            </div>
            {error && (
                <p role="status" className="flex items-start gap-1.5 border-t px-4 py-2 text-xs text-destructive">
                    <CircleAlert className="mt-px size-3.5 shrink-0" />
                    Line {error.line}: {error.message}
                </p>
            )}
            <div className="flex flex-wrap items-center gap-2 border-t px-4 py-3">
                {children}
                <Toggle variant="outline" className="data-[state=on]:border-inspect data-[state=on]:text-inspect" pressed={inspection.inspecting} onPressedChange={inspection.toggle}>
                    <Eye /> Inspect
                </Toggle>
                <Button variant="outline" onClick={openInEditor}>
                    Open in editor
                </Button>
                {changed && (
                    <Button variant="ghost" className="text-muted-foreground" onClick={reset}>
                        Reset code
                    </Button>
                )}
            </div>
        </div>
    );
}

const ignore = () => {};
