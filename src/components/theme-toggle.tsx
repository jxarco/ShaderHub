import { Monitor, Moon, Settings, Sun } from 'lucide-react';
import { useRef, useState } from 'react';
import { SettingsDialog } from '@/components/settings-dialog';
import { Button } from '@/components/ui/button';
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuSeparator, DropdownMenuTrigger } from '@/components/ui/dropdown-menu';
import { useTheme, type Theme } from '@/hooks/use-theme';

const THEMES = [
    { value: 'light', label: 'Light', Icon: Sun },
    { value: 'dark', label: 'Dark', Icon: Moon },
    { value: 'system', label: 'System', Icon: Monitor }
] as const;

/** The theme, and the way to the rest of the settings. */
export function ThemeToggle() {
    const { theme, setTheme } = useTheme();
    const [open, setOpen] = useState(false);
    const trigger = useRef<HTMLButtonElement>(null);
    const { Icon } = THEMES.find(({ value }) => value === theme)!;
    return (
        <>
            <DropdownMenu>
                <DropdownMenuTrigger asChild>
                    <Button ref={trigger} variant="ghost" size="icon" aria-label="Theme and settings">
                        <Icon />
                    </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end">
                    <DropdownMenuRadioGroup value={theme} onValueChange={(value) => setTheme(value as Theme)}>
                        {THEMES.map(({ value, label, Icon }) => (
                            <DropdownMenuRadioItem key={value} value={value}>
                                <Icon /> {label}
                            </DropdownMenuRadioItem>
                        ))}
                    </DropdownMenuRadioGroup>
                    <DropdownMenuSeparator />
                    <DropdownMenuItem onSelect={() => setOpen(true)}>
                        <Settings /> Settings
                    </DropdownMenuItem>
                </DropdownMenuContent>
            </DropdownMenu>
            <SettingsDialog open={open} onOpenChange={setOpen} onClosed={() => trigger.current?.focus()} />
        </>
    );
}
