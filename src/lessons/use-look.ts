import { useCallback, useRef, useState } from 'react';
import { toast } from 'sonner';
import type { useInspecting } from '@/editor/use-inspecting';
import { findCode } from './look';

/** Makes `Look` work: selects the code in the editor, starts inspecting it and brings the canvas into view. */
export function useLook(code: string, { toggle }: ReturnType<typeof useInspecting>) {
    const canvas = useRef<HTMLDivElement>(null);
    const [selection, setSelection] = useState<{ from: number; to: number } | null>(null);
    const look = useCallback(
        (text: string) => {
            const found = findCode(code, text);
            if (!found) {
                toast(`Your code has no ${text}`, { description: 'Reset the code to get it back.' });
                return;
            }
            setSelection(found);
            toggle(true);
            canvas.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        },
        [code, toggle]
    );
    return { canvas, selection, look };
}
