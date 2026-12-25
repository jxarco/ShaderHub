import { Monitor, Moon, PanelLeft, PanelRight, Sun } from 'lucide-react';
import { useState } from 'react';
import { useMatch } from 'react-router';
import { Choice } from '@/components/choice';
import { SettingsIcon } from '@/components/settings-icon';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog';
import { changeSettings, DEFAULTS, RESOLUTIONS, useSettings, type Settings } from '@/data/settings';
import { SAMPLE_COUNTS, webglSamples } from '@/engine/antialiasing';
import { useTheme } from '@/hooks/use-theme';
import { cn } from '@/lib/utils';

const THEMES = [
    { value: 'light', label: 'Light', Icon: Sun },
    { value: 'dark', label: 'Dark', Icon: Moon },
    { value: 'system', label: 'System', Icon: Monitor }
] as const;

/**
 * The button and what it opens. Everything changes right away, so it stays out of the way of the shader: below it on a
 * phone, and over the code on a big screen. It is not modal, so the button works while it is open, and is what closes it.
 */
export function SettingsDialog() {
    const [open, setOpen] = useState(false);
    const { previewSide } = useSettings();
    const inEditor = useMatch('/shader/:id') !== null;
    return (
        <Dialog open={open} onOpenChange={setOpen} modal={false}>
            <DialogTrigger asChild>
                <Button variant="ghost" size="icon" aria-label="Settings">
                    <SettingsIcon open={open} />
                </Button>
            </DialogTrigger>
            <DialogContent
                showCloseButton={false}
                className={cn(
                    'top-auto bottom-4 max-h-[calc(100dvh-5rem)] translate-y-0 overflow-y-auto shadow-xl sm:top-14 sm:right-4 sm:bottom-auto sm:left-auto sm:max-w-md sm:translate-x-0',
                    inEditor && previewSide === 'right' && 'min-[56.25rem]:right-auto min-[56.25rem]:left-4'
                )}
            >
                <DialogHeader>
                    <DialogTitle>Settings</DialogTitle>
                    <DialogDescription>They stay in this browser, with or without an account.</DialogDescription>
                </DialogHeader>
                <Choices />
            </DialogContent>
        </Dialog>
    );
}

function Choices() {
    const settings = useSettings();
    const { theme, setTheme } = useTheme();
    // Asking opens a graphics context, so only once
    const [inWebgl] = useState(webglSamples);
    const highest = inWebgl.at(-1);
    const changed = theme !== 'system' || (Object.keys(DEFAULTS) as (keyof Settings)[]).some((key) => settings[key] !== DEFAULTS[key]);
    return (
        <div className="grid gap-6 pt-1">
            <Choice title="Theme" value={theme} options={THEMES} onChange={setTheme} />
            <Choice
                title="Side of the preview"
                text="In the editor, next to the code. Narrow screens have it on top."
                value={settings.previewSide}
                options={[
                    { value: 'left', label: 'Left', Icon: PanelLeft },
                    { value: 'right', label: 'Right', Icon: PanelRight }
                ]}
                onChange={(previewSide) => changeSettings({ previewSide })}
            />
            <Choice
                title="Antialiasing"
                text="Smooth edges for the models of Mesh passes. More is smoother, and more work."
                note={`WebGPU only has 4×, so in WGSL the other numbers are 4× too.${highest && highest < 8 ? ` In GLSL, this device goes up to ${highest}×.` : ''}`}
                value={settings.antialiasing}
                options={SAMPLE_COUNTS.map((count) => ({ value: count, label: count ? `${count}×` : 'Off', disabled: count > 0 && inWebgl.length > 0 && !inWebgl.includes(count) }))}
                onChange={(antialiasing) => changeSettings({ antialiasing })}
            />
            <Choice
                title="Resolution"
                text="How many pixels shaders draw. If yours are slow, start here: half is a quarter of the work."
                value={settings.resolution}
                options={RESOLUTIONS.map((share) => ({ value: share, label: share === 1 ? 'Full' : `${share * 100}%` }))}
                onChange={(resolution) => changeSettings({ resolution })}
            />
            <Choice
                title="Previews in cards"
                text="Runs a shader when the mouse is over its card."
                value={settings.previews}
                options={[
                    { value: true, label: 'On' },
                    { value: false, label: 'Off' }
                ]}
                onChange={(previews) => changeSettings({ previews })}
            />
            <Button
                variant="outline"
                className="justify-self-start"
                disabled={!changed}
                onClick={() => {
                    changeSettings(DEFAULTS);
                    setTheme('system');
                }}
            >
                Back to the defaults
            </Button>
        </div>
    );
}
