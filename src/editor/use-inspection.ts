import { useCallback, useEffect, useRef, useState, type PointerEvent } from 'react';
import type { Engine, InspectionOutcome, Probe } from '@/engine/engine';
import type { InspectMode, InspectTarget } from '@/engine/inspect';
import type { Project } from '@/format/project';

const TARGET_DELAY = 40;
const EDIT_DELAY = 220;
/** A press that moves less than this is a click, not an orbit. */
const CLICK_DISTANCE = 4;

/** Keeps the engine showing the inspected expression, and follows the pointer to read its values. */
export function useInspection(engine: Engine | null, project: Project, target: InspectTarget | null, mode: InspectMode) {
    const [outcome, setOutcome] = useState<InspectionOutcome | null>(null);
    const [probe, setProbe] = useState<Probe | null>(null);
    const [pinned, setPinned] = useState(false);
    const press = useRef<{ x: number; y: number } | null>(null);
    const inspected = useRef<Project | null>(null);

    const on = target !== null;
    useEffect(() => {
        if (!engine || !target) return;
        let stale = false;
        const timer = setTimeout(
            async () => {
                inspected.current = project;
                const result = await engine.inspect(project, target);
                if (result && !stale) setOutcome(result);
            },
            inspected.current === project ? TARGET_DELAY : EDIT_DELAY
        );
        return () => {
            stale = true;
            clearTimeout(timer);
        };
    }, [engine, project, target]);

    useEffect(() => {
        if (!engine || !on) return;
        return () => {
            engine.stopInspecting();
            engine.setProbe(null);
            inspected.current = null;
            setOutcome(null);
            setProbe(null);
            setPinned(false);
        };
    }, [engine, on]);

    useEffect(() => engine?.setInspectMode(mode), [engine, mode]);

    const locate = (event: PointerEvent<HTMLElement>) => {
        const canvas = event.currentTarget.querySelector('canvas')!;
        const bounds = canvas.getBoundingClientRect();
        return { x: ((event.clientX - bounds.x) / bounds.width) * canvas.width, y: ((event.clientY - bounds.y) / bounds.height) * canvas.height };
    };

    const handlers = {
        onPointerDown: useCallback((event: PointerEvent<HTMLElement>) => {
            press.current = event.target instanceof HTMLCanvasElement ? { x: event.clientX, y: event.clientY } : null;
        }, []),
        onPointerMove: (event: PointerEvent<HTMLElement>) => {
            if (on && !pinned && event.target instanceof HTMLCanvasElement) engine?.setProbe(locate(event));
        },
        onPointerUp: (event: PointerEvent<HTMLElement>) => {
            const start = press.current;
            press.current = null;
            if (!on || !start || Math.hypot(event.clientX - start.x, event.clientY - start.y) > CLICK_DISTANCE) return;
            engine?.setProbe(locate(event));
            setPinned(!pinned);
        },
        onPointerLeave: () => {
            if (on && !pinned) engine?.setProbe(null);
        }
    };

    return { outcome, probe, pinned, setProbe, handlers };
}
