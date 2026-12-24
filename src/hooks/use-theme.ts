import { useSyncExternalStore } from 'react';

export type Theme = 'light' | 'dark' | 'system';

const KEY = 'shaderhub:theme';
const listeners = new Set<() => void>();
const prefersDark = matchMedia('(prefers-color-scheme: dark)');

let theme: Theme = read();

function read(): Theme {
    try {
        const stored = localStorage.getItem(KEY);
        return stored === 'light' || stored === 'dark' ? stored : 'system';
    } catch {
        return 'system';
    }
}

// index.html does the same before the first paint
function apply() {
    document.documentElement.classList.toggle('dark', theme === 'dark' || (theme === 'system' && prefersDark.matches));
}

prefersDark.addEventListener('change', apply);

function setTheme(next: Theme) {
    theme = next;
    try {
        localStorage.setItem(KEY, next);
    } catch {
        // The choice lasts until the page closes
    }
    apply();
    listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

export const useTheme = () => ({ theme: useSyncExternalStore(subscribe, () => theme), setTheme });
