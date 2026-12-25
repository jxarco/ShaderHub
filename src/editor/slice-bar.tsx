import { useLayoutEffect, useRef, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { cn } from '@/lib/utils';

interface Props {
    /** How many slices there are. */
    size: number;
    /** From 0 to 1. */
    depth: number;
    /** The inspection has a bar at the top, and another one at the bottom of a narrow canvas. */
    inspecting: boolean;
    onChange: (depth: number) => void;
}

/** Goes through a volume, which only shows one slice at a time. The slice is a square, so this goes where the canvas has room next to it. */
export function SliceBar({ size, depth, inspecting, onChange }: Props) {
    const bar = useRef<HTMLDivElement>(null);
    const [wide, setWide] = useState(true);
    useLayoutEffect(() => {
        const canvas = bar.current!.parentElement!;
        const observer = new ResizeObserver(() => setWide(canvas.clientWidth > canvas.clientHeight));
        observer.observe(canvas);
        return () => observer.disconnect();
    }, []);
    const layer = Math.floor(depth * size);
    return (
        <div
            ref={bar}
            className={cn(
                'absolute z-10 flex cursor-default items-center gap-3 rounded-lg border bg-card text-xs',
                wide ? 'inset-y-3 left-3 my-auto max-h-64 w-13 flex-col py-3' : 'inset-x-3 bottom-3 mx-auto max-w-xs px-3 py-2',
                inspecting && (wide ? 'top-16 @max-md:bottom-15' : '@max-md:bottom-15 @max-2xs:bottom-3')
            )}
        >
            <span className="font-medium">Slice</span>
            {/* The middle of each voxel */}
            <Slider
                aria-label="Slice"
                orientation={wide ? 'vertical' : 'horizontal'}
                className="min-h-0! flex-1"
                value={[layer]}
                min={0}
                max={size - 1}
                step={1}
                onValueChange={([next]) => onChange((next + 0.5) / size)}
            />
            <span title="voxel.z" className="min-w-6 text-center font-mono text-muted-foreground tabular-nums">
                {layer}
            </span>
        </div>
    );
}
