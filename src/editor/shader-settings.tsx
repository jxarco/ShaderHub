import { SlidersHorizontal } from 'lucide-react';
import { useState } from 'react';
import { Choice } from '@/components/choice';
import { IconButton } from '@/components/icon-button';
import { Button } from '@/components/ui/button';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import type { CommunityShader } from '@/data/community';
import type { Size } from '@/engine/engine';
import { ASPECT_NAMES, ASPECTS, type Aspect } from '@/format/project';

interface Props {
    aspect: Aspect | undefined;
    /** Of the canvas, in pixels. */
    size: Size | null;
    /** What the account of its author has. Only they can change it. */
    shader: CommunityShader | null;
    onAspect: (aspect: Aspect | undefined) => void;
    onDetails: () => void;
}

const OPTIONS: { value: Aspect | 'fill'; label: string }[] = [{ value: 'fill', label: 'Fill' }, ...(Object.keys(ASPECTS) as Aspect[]).map((value) => ({ value, label: ASPECT_NAMES[value] }))];

/** What belongs to one shader, next to its canvas to see how it changes. The settings of ShaderHub are apart. */
export function ShaderSettings({ aspect, size, shader, onAspect, onDetails }: Props) {
    const [open, setOpen] = useState(false);
    return (
        <Popover open={open} onOpenChange={setOpen}>
            <PopoverTrigger asChild>
                <IconButton label="Shader settings">
                    <SlidersHorizontal />
                </IconButton>
            </PopoverTrigger>
            <PopoverContent align="end" collisionPadding={12} aria-label="Shader settings" className="w-80 max-w-[calc(100vw-24px)] gap-4 p-4">
                <Choice
                    title="Aspect"
                    text="The shape of the result, here and in other pages."
                    note={aspect ? 'Whatever the space is, it keeps this shape.' : 'It takes all the space there is.'}
                    value={aspect ?? 'fill'}
                    options={OPTIONS}
                    onChange={(value) => onAspect(value === 'fill' ? undefined : value)}
                />
                {size && (
                    <p className="flex justify-between gap-4">
                        <span>Drawing at</span>
                        <span className="font-mono text-xs leading-5 text-muted-foreground tabular-nums">
                            {size.width} × {size.height}
                        </span>
                    </p>
                )}
                {shader && (
                    <div className="flex items-center justify-between gap-4 border-t pt-4">
                        <p className="text-muted-foreground">
                            {!shader.isPublic ? 'Private' : shader.remixable ? 'Public, with copies' : 'Public, without copies'}
                        </p>
                        <Button
                            size="sm"
                            variant="outline"
                            onClick={() => {
                                setOpen(false);
                                onDetails();
                            }}
                        >
                            Edit details
                        </Button>
                    </div>
                )}
            </PopoverContent>
        </Popover>
    );
}
