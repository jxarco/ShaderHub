import { Search } from 'lucide-react';
import { useEffect, useEffectEvent, useState, type ComponentType } from 'react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';
import type { PaletteProps } from './search-palette';

const MAC = /Mac|iPhone|iPad/.test(navigator.userAgent);

/** Opens the search of the whole site, also with its shortcut. Only an icon in the editor, and where there is no room for more. */
export function SearchButton({ compact = false }: { compact?: boolean }) {
    const [open, setOpen] = useState(false);
    // It knows every lesson, chapter and snippet, so it is only downloaded by who uses it
    const [Palette, setPalette] = useState<ComponentType<PaletteProps> | null>(null);

    const show = () => {
        setOpen(true);
        if (Palette) return;
        import('./search-palette').then(
            ({ SearchPalette }) => setPalette(() => SearchPalette),
            () => {
                setOpen(false);
                toast.error('The search could not be opened', { description: 'Check your connection and try again.' });
            }
        );
    };

    const onShortcut = useEffectEvent((event: KeyboardEvent) => {
        // On a Mac, Ctrl K deletes the rest of the line
        const pressed = MAC ? event.metaKey && !event.ctrlKey : event.ctrlKey && !event.metaKey;
        if (event.key.toLowerCase() !== 'k' || !pressed || event.shiftKey || event.altKey) return;
        event.preventDefault();
        if (event.repeat) return;
        if (open) setOpen(false);
        // Not over a dialog that waits for an answer. One that is closing is still there for a moment
        else if (!document.querySelector('[data-slot=dialog-overlay][data-state=open]')) show();
    });
    useEffect(() => {
        const listen = (event: KeyboardEvent) => onShortcut(event);
        window.addEventListener('keydown', listen);
        return () => window.removeEventListener('keydown', listen);
    }, []);

    return (
        <>
            <Button
                variant="ghost"
                size="icon"
                aria-label="Search"
                aria-haspopup="dialog"
                aria-keyshortcuts={MAC ? 'Meta+K' : 'Control+K'}
                onClick={show}
                className={cn(!compact && 'lg:h-9 lg:w-48 lg:justify-start lg:gap-2 lg:border-border lg:px-2.5 lg:text-muted-foreground lg:dark:border-input lg:dark:bg-input/30')}
            >
                <Search />
                {!compact && (
                    <>
                        <span className="font-normal max-lg:hidden">Search</span>
                        <kbd className="ml-auto font-sans text-xs max-lg:hidden">{MAC ? '⌘K' : 'Ctrl K'}</kbd>
                    </>
                )}
            </Button>
            {Palette && <Palette open={open} onOpenChange={setOpen} />}
        </>
    );
}
