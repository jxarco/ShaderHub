import { useSyncExternalStore } from 'react';
import { DEFAULT_SAMPLES, SAMPLE_COUNTS, type Samples } from '@/engine/antialiasing';

/** What someone prefers in this browser, with an account or without it. */

export const RESOLUTIONS = [1, 0.75, 0.5] as const;
export const SIDES = ['left', 'right'] as const;

export interface Settings {
    antialiasing: Samples;
    /** How much of the resolution of the screen shaders use. */
    resolution: (typeof RESOLUTIONS)[number];
    /** Whether cards run their shader under the mouse. */
    previews: boolean;
    /** Where the editor shows the result, when it fits next to the code. */
    previewSide: (typeof SIDES)[number];
}

export const DEFAULTS: Settings = { antialiasing: DEFAULT_SAMPLES, resolution: 1, previews: true, previewSide: 'left' };

const KEY = 'shaderhub:settings';

/** Anything missing or strange goes back to its default. */
export function parseSettings(text: string | null): Settings {
    let saved: Partial<Record<keyof Settings, unknown>> = {};
    try {
        saved = (JSON.parse(text ?? '{}') as typeof saved | null) ?? {};
    } catch {
        // Not something that this page wrote
    }
    return {
        antialiasing: SAMPLE_COUNTS.find((count) => count === saved.antialiasing) ?? DEFAULTS.antialiasing,
        resolution: RESOLUTIONS.find((share) => share === saved.resolution) ?? DEFAULTS.resolution,
        previews: typeof saved.previews === 'boolean' ? saved.previews : DEFAULTS.previews,
        previewSide: SIDES.find((side) => side === saved.previewSide) ?? DEFAULTS.previewSide
    };
}

function read(): Settings {
    try {
        return parseSettings(localStorage.getItem(KEY));
    } catch {
        return DEFAULTS;
    }
}

let settings = read();
const listeners = new Set<() => void>();
const tell = () => listeners.forEach((listener) => listener());

// Changing them in another tab also counts here
window.addEventListener('storage', ({ key }) => {
    if (key !== KEY && key !== null) return;
    settings = read();
    tell();
});

export const getSettings = () => settings;

export function changeSettings(changes: Partial<Settings>) {
    settings = { ...settings, ...changes };
    try {
        localStorage.setItem(KEY, JSON.stringify(settings));
    } catch {
        // They last until the page closes
    }
    tell();
}

function subscribe(listener: () => void) {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

export const useSettings = () => useSyncExternalStore(subscribe, getSettings);
