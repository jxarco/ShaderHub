import { useCallback, useState } from 'react';
import { LANGUAGES, type Language } from '@/format/project';

const KEY = 'shaderhub:language';

/** The last language chosen in this browser, or the best one it can run. */
export function preferredLanguage(): Language {
    try {
        const saved = LANGUAGES.find((language) => language === localStorage.getItem(KEY));
        if (saved) return saved;
    } catch {
        // Without storage, every visit starts from the default
    }
    return 'gpu' in navigator ? 'wgsl' : 'glsl';
}

export function useLanguage() {
    const [language, setState] = useState(preferredLanguage);
    const setLanguage = useCallback((next: Language) => {
        setState(next);
        try {
            localStorage.setItem(KEY, next);
        } catch {
            // It still applies to this visit
        }
    }, []);
    return { language, setLanguage };
}
