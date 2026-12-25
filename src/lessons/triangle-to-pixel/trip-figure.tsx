import { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { cn } from '@/lib/utils';
import { carMesh } from '../car/car';
import { Screen, useTurn, VIEW } from '../car/screen';
import { COARSE, paintColors, paintFragments, paintPicture, paintTriangles, paintVertices } from './stages';

const [WIDTH, HEIGHT] = [1280, 800];

/** All the way of the car. Each stage is swept over the one before. */
export function TripFigure() {
    const [at, setAt] = useState(1.45);
    const { turn, props } = useTurn();
    const car = useMemo(() => carMesh(), []);
    const camera = { ...VIEW, ...turn };

    const stages = [
        { name: 'Vertices', paint: paintVertices, text: `${car.vertices.length} points in space. That is all the model is: a list of positions.` },
        { name: 'Triangles', paint: paintTriangles, text: `${car.triangles.length} triangles that join those points three by three, and make a surface.` },
        { name: 'Fragments', paint: paintFragments, text: `The pixels that the triangles touch, on a screen of only ${COARSE.width} by ${COARSE.height}. They have a place, but no color yet.` },
        { name: 'Colors', paint: paintColors, text: 'A small program has run once for each of them, and given it a color.' },
        { name: 'Picture', paint: paintPicture, text: 'The same thing with many more pixels, and you stop seeing them.' }
    ];
    const stage = Math.min(stages.length - 1, Math.floor(at));
    const next = stages[stage + 1];
    const swept = at - stage;

    return (
        <>
            <div {...props}>
                <Screen
                    width={WIDTH}
                    height={HEIGHT}
                    label={`The car as ${stages[Math.round(at)].name.toLowerCase()}`}
                    paint={(context) => {
                        stages[stage].paint(context, car, camera);
                        if (!next || !swept) return;
                        const edge = swept * WIDTH;
                        context.save();
                        context.beginPath();
                        context.rect(0, 0, edge, HEIGHT);
                        context.clip();
                        next.paint(context, car, camera);
                        context.restore();
                        context.fillStyle = '#ffffff';
                        context.fillRect(edge - 1.5, 0, 3, HEIGHT);
                    }}
                />
            </div>
            <div className="border-t px-5 pt-5 pb-4">
                <div className="mx-6 sm:mx-8">
                    <Slider aria-label="Stage of the trip" min={0} max={stages.length - 1} step={0.01} value={[at]} onValueChange={([to]) => setAt(to)} />
                    <div className="relative mt-2.5 h-8">
                        {stages.map(({ name }, i) => (
                            <button
                                key={name}
                                type="button"
                                aria-pressed={Math.round(at) === i}
                                onClick={() => setAt(i)}
                                style={{ left: `${(i / (stages.length - 1)) * 100}%` }}
                                className={cn(
                                    'absolute -translate-x-1/2 rounded-md px-1 py-1 text-xs outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 sm:text-sm',
                                    Math.round(at) === i ? 'font-semibold' : 'text-muted-foreground'
                                )}
                            >
                                {name}
                            </button>
                        ))}
                    </div>
                </div>
                <p className="mt-2 min-h-[3lh] text-[15px] leading-relaxed sm:min-h-[2lh]">{stages[Math.round(at)].text}</p>
            </div>
        </>
    );
}
