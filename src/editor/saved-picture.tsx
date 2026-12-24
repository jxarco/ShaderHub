import type { OpenedShader } from '@/data/community';
import type { MissingFeature } from '@/format/v1';

const NAMES: Record<MissingFeature, string> = {
    compute: 'compute passes',
    cubemap: 'cubemaps',
    keyboard: 'the keyboard',
    preprocessor: 'preprocessor directives',
    sound: 'sound',
    texture: 'textures',
    uniforms: 'its own uniforms',
    video: 'video'
};
const names = new Intl.ListFormat('en', { type: 'conjunction' });

/** In place of the preview, for a shader that needs something this version does not have yet. */
export function SavedPicture({ opened: { shader, missing } }: { opened: OpenedShader }) {
    return (
        <section aria-label="Preview" className="flex min-h-0 flex-1 flex-col">
            <div className="grid min-h-0 flex-1 place-items-center bg-black">
                {shader.picture && <img src={shader.picture} alt={`${shader.name}, as its author saved it`} className="max-h-full w-full object-contain" />}
            </div>
            <div role="note" className="border-y px-4 py-3 text-sm">
                <p className="font-medium">This shader can’t run here yet</p>
                <p className="mt-0.5 text-muted-foreground">
                    It uses {names.format(missing.map((feature) => NAMES[feature]))}, which this version does not support for now. You can read its code, and this is the picture its author saved.
                </p>
            </div>
        </section>
    );
}
