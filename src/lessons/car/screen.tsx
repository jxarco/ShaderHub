import { useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import { cn } from '@/lib/utils';
import { BACKGROUND, type Buffers, type Camera, type Vec3 } from './raster';

/** Where the car is seen from, if nobody moves it. */
export const VIEW: Camera = { yaw: -0.6, pitch: 0.28, distance: 6.2, focal: 3.2 };

export const css = ([r, g, b]: Vec3) => `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)})`;

interface ScreenProps {
    width: number;
    height: number;
    label: string;
    paint: (context: CanvasRenderingContext2D) => void;
    className?: string;
    children?: ReactNode;
}

/** A canvas that shows its pixels as squares. It has the same dark background in both themes, like a screen. */
export function Screen({ width, height, label, paint, className, children }: ScreenProps) {
    const canvas = useRef<HTMLCanvasElement>(null);
    useLayoutEffect(() => {
        const context = canvas.current!.getContext('2d')!;
        context.imageSmoothingEnabled = false;
        paint(context);
    });
    return (
        <div className={cn('relative', className)}>
            <canvas ref={canvas} width={width} height={height} role="img" aria-label={label} className="block w-full" style={{ imageRendering: 'pixelated', backgroundColor: css(BACKGROUND) }} />
            {children}
        </div>
    );
}

let scratch: HTMLCanvasElement | null = null;

/** Fills a canvas with a picture of any size. */
export function paintPixels(context: CanvasRenderingContext2D, { width, height, color }: Pick<Buffers, 'width' | 'height' | 'color'>) {
    scratch ??= document.createElement('canvas');
    Object.assign(scratch, { width, height });
    scratch.getContext('2d')!.putImageData(new ImageData(color, width, height), 0, 0);
    context.drawImage(scratch, 0, 0, context.canvas.width, context.canvas.height);
}

const KEYS: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
/** A press that moves less than this is a click. */
const CLICK_DISTANCE = 4;

/** Turns the car with the pointer or with the arrows of the keyboard. A click gives its place, from 0 to 1. */
export function useTurn(onClick?: (x: number, y: number) => void) {
    const [turn, setTurn] = useState({ yaw: VIEW.yaw, pitch: VIEW.pitch });
    const last = useRef<{ x: number; y: number; moved: number } | null>(null);
    const by = (right: number, down: number) => setTurn(({ yaw, pitch }) => ({ yaw: yaw + right, pitch: Math.min(1.45, Math.max(-0.1, pitch + down)) }));
    const props = {
        tabIndex: 0,
        role: 'group',
        'aria-label': 'The car. Turn it with the arrow keys',
        className: 'cursor-grab touch-pan-y outline-none focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset active:cursor-grabbing',
        onPointerDown: (event: PointerEvent<HTMLElement>) => {
            event.currentTarget.setPointerCapture(event.pointerId);
            last.current = { x: event.clientX, y: event.clientY, moved: 0 };
        },
        onPointerMove: ({ clientX, clientY }: PointerEvent<HTMLElement>) => {
            if (!last.current) return;
            const [right, down] = [clientX - last.current.x, clientY - last.current.y];
            last.current = { x: clientX, y: clientY, moved: last.current.moved + Math.hypot(right, down) };
            by(right * 0.01, down * 0.01);
        },
        onPointerUp: (event: PointerEvent<HTMLElement>) => {
            const box = event.currentTarget.getBoundingClientRect();
            if (last.current && last.current.moved < CLICK_DISTANCE) onClick?.((event.clientX - box.x) / box.width, (event.clientY - box.y) / box.height);
            last.current = null;
        },
        onPointerCancel: () => (last.current = null),
        onKeyDown: (event: KeyboardEvent) => {
            const step = KEYS[event.key];
            if (!step) return;
            event.preventDefault();
            by(step[0] * 0.12, step[1] * 0.12);
        }
    };
    return { turn, props };
}
