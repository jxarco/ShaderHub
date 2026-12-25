import { ArrowDown, ArrowRight } from 'lucide-react';
import { useMemo, useState } from 'react';
import { cn } from '@/lib/utils';
import { carMesh } from '../car/car';
import { covered, render } from '../car/raster';
import { Screen, VIEW } from '../car/screen';
import { paintColors, paintDepth, paintFragments, paintPicture, paintTriangles, paintVertices, type Paint } from './stages';

const [WIDTH, HEIGHT] = [800, 500];

interface Stage {
    name: string;
    paint: Paint;
    who: string;
    text: string;
    input: string;
    output: string;
    runs: string;
}

/** The whole way with the names that everyone uses. Each stage says what goes in, what comes out, and how many times it runs. */
export function PipelineFigure() {
    const [at, setAt] = useState(0);
    const car = useMemo(() => carMesh(), []);
    const fragments = useMemo(() => covered(render(WIDTH, HEIGHT, car, VIEW)).toLocaleString('en'), [car]);
    const [vertices, triangles] = [car.vertices.length, car.triangles.length];

    const stages: Stage[] = [
        { name: 'Draw call', paint: paintVertices, who: 'Your application, on the CPU', text: 'The order that starts everything: draw this mesh, with these shaders and these settings.', input: 'A mesh, in the memory of the GPU', output: 'Work for the GPU', runs: 'Once for each mesh and material' },
        { name: 'Vertex shader', paint: paintVertices, who: 'You write it', text: 'Takes each vertex from the model to its place in front of the camera, and prepares what the fragments will need.', input: 'One vertex, with its data', output: 'Its position for the screen', runs: `Once for each vertex: ${vertices}` },
        { name: 'Rasterizer', paint: paintFragments, who: 'Fixed in the hardware', text: 'Divides by the distance, finds the pixels with their center inside of each triangle, and mixes the data of its three vertices for each of them.', input: 'Three vertices on the screen', output: 'Fragments, with their mixed data', runs: `Once for each triangle: ${triangles}` },
        { name: 'Fragment shader', paint: paintColors, who: 'You write it', text: 'Decides the color, with textures, light and anything else you can think of. Most of the look of a picture is here, and most of its cost too.', input: 'One fragment, with its mixed data', output: 'One color', runs: `Once for each fragment, about ${fragments} here` },
        { name: 'Depth test', paint: paintDepth, who: 'Fixed, with settings', text: 'Keeps the fragment if it is closer than what the pixel already had. If the material is transparent, it also blends both colors.', input: 'One fragment, with its color and its distance', output: 'It stays, or it is thrown away', runs: 'Once for each fragment' },
        { name: 'Framebuffer', paint: paintPicture, who: 'Memory of the GPU', text: 'The grid of numbers from the beginning of the lesson. When every object is drawn, it goes to the screen, and the next frame starts.', input: 'The fragments that won', output: 'The picture', runs: `${(WIDTH * HEIGHT).toLocaleString('en')} pixels, 60 times a second` }
    ];
    const stage = stages[at];

    return (
        <>
            <ol className="grid grid-cols-2 gap-x-6 gap-y-2.5 border-t px-5 py-4 min-[480px]:grid-cols-3">
                {stages.map(({ name }, i) => (
                    <li key={name} className="relative">
                        <button
                            type="button"
                            aria-pressed={i === at}
                            onClick={() => setAt(i)}
                            className={cn(
                                'flex min-h-11 w-full items-center gap-2 rounded-lg border px-3 py-2 text-left text-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/50',
                                i === at ? 'border-foreground bg-foreground font-semibold text-background' : 'bg-background hover:bg-secondary'
                            )}
                        >
                            <span className="font-mono text-xs opacity-70">{i + 1}</span> {name}
                        </button>
                        {i < stages.length - 1 && <ArrowRight aria-hidden className={cn('absolute top-1/2 -right-5 size-4 -translate-y-1/2 text-muted-foreground', i % 2 === 1 && 'max-[479px]:hidden', i % 3 === 2 && 'min-[480px]:hidden')} />}
                    </li>
                ))}
            </ol>
            <div className="grid border-t sm:grid-cols-2">
                <Screen width={WIDTH} height={HEIGHT} label={`The car at the stage ${stage.name}`} paint={(context) => (at === 1 ? paintTriangles : stage.paint)(context, car, VIEW)} className="self-center" />
                <div className="flex flex-col gap-3 px-5 py-4 text-sm leading-relaxed max-sm:border-t sm:border-l">
                    <p className="text-[15px]">
                        <span className="block text-xs text-muted-foreground">{stage.who}</span>
                        {stage.text}
                    </p>
                    <dl className="grid justify-items-start gap-1">
                        <div>
                            <dt className="inline text-muted-foreground">In: </dt>
                            <dd className="inline">{stage.input}</dd>
                        </div>
                        <ArrowDown aria-hidden className="size-4 text-muted-foreground" />
                        <div>
                            <dt className="inline text-muted-foreground">Out: </dt>
                            <dd className="inline font-medium">{stage.output}</dd>
                        </div>
                        <div className="mt-2">
                            <dt className="text-xs text-muted-foreground">It runs</dt>
                            <dd>{stage.runs}</dd>
                        </div>
                    </dl>
                </div>
            </div>
        </>
    );
}
