import type { ReactNode } from 'react';
import { ShaderCanvas } from '@/editor/shader-canvas';
import type { Project } from '@/format/project';
import { WhenNear } from './when-near';

const ignore = () => {};

/** A shader that runs inside of a figure, without its code. */
export function LiveFigure({ project, label, className, children }: { project: Project; label: string; className: string; children?: ReactNode }) {
    return (
        <div className="relative">
            <WhenNear className={`bg-black ${className}`}>
                <ShaderCanvas inPage project={project} label={label} className="size-full" inspecting={false} inspectTarget={null} onStopInspecting={ignore} onDiagnostics={ignore} />
            </WhenNear>
            {children}
        </div>
    );
}
