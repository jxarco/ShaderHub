import type { ComponentProps } from 'react';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import type { Language } from '@/format/project';

interface Props {
    language: Language;
    onChange: (language: Language) => void;
    size?: ComponentProps<typeof ToggleGroup>['size'];
}

export function LanguageToggle({ language, onChange, size }: Props) {
    return (
        <ToggleGroup type="single" variant="outline" size={size} spacing={0} aria-label="Language" value={language} onValueChange={(value) => value && onChange(value as Language)}>
            <ToggleGroupItem value="wgsl" className="px-3! text-muted-foreground data-[state=on]:text-foreground">
                WGSL on WebGPU
            </ToggleGroupItem>
            <ToggleGroupItem value="glsl" className="px-3! text-muted-foreground data-[state=on]:text-foreground">
                GLSL on WebGL
            </ToggleGroupItem>
        </ToggleGroup>
    );
}
