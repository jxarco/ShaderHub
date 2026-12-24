import { CircleAlert, Eye } from 'lucide-react';
import { useMemo, useState, type ReactNode } from 'react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Toggle } from '@/components/ui/toggle';
import { CodeEditor } from '@/editor/code-editor';
import type { useInspecting } from '@/editor/use-inspecting';
import type { Diagnostic } from '@/engine/types';
import { createId, emptyChannels, type Language, type Pass } from '@/format/project';
import { useOpenProject } from '@/hooks/use-open-project';
import { hiddenCode, lessonProject, READER_PASS, type Lesson } from './lesson';

interface Props {
    lesson: Lesson;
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
    /** The main action. */
    children?: ReactNode;
}

/** A code editor for the visible part of a lesson pass, with its actions. */
export function LessonCode({ lesson, language, id, code, onChange, changed, diagnostics, inspection, selection, children }: Props) {
    // The editor owns its text, so replacing it from outside needs a new one
    const [revision, setRevision] = useState(0);
    const open = useOpenProject();
    const hidden = hiddenCode(language);
    const hiddenLines = hidden.split('\n').length - 1;

    const passId = `${id}:${revision}`;
    const pass = useMemo<Pass>(() => ({ id: passId, type: 'mesh', name: 'Lesson', code, channels: emptyChannels() }), [passId, code]);
    const visible = useMemo(
        () => diagnostics.filter((diagnostic) => diagnostic.passId === READER_PASS).map((diagnostic) => ({ ...diagnostic, passId, line: Math.max(1, diagnostic.line - hiddenLines) })),
        [diagnostics, passId, hiddenLines]
    );
    const error = visible[0];

    const replace = (next: string | null) => {
        onChange(next);
        setRevision((current) => current + 1);
    };
    const reset = () => {
        replace(null);
        toast('Code reset', { action: { label: 'Undo', onClick: () => replace(code) } });
    };
    const openInEditor = () => {
        const project = lessonProject(lesson, language, code);
        open({ ...project, id: createId(), updatedAt: Date.now() }, { reuse: true });
    };

    return (
        <div className="flex min-w-0 flex-col">
            <div className="min-h-40 flex-1">
                <CodeEditor
                    pass={pass}
                    language={language}
                    diagnostics={visible}
                    inspecting={inspection.inspecting}
                    selection={selection}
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
