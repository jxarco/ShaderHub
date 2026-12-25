import { useState } from 'react';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import { PlayButton, useClock } from '../book/clock';
import { Control, Controls } from '../book/control';
import { C, LIGHT } from '../book/handle';
import { curveOf, PlotFrame, TAU, type Plot } from './curve';

const PLOT: Plot = { left: 30, right: 468, middle: 110, unit: 64, span: 2, reach: 1.4 };
const MOST = 12;

interface Wave {
    amplitude: number;
    frequency: number;
    /** How fast it moves to the right, for water. */
    speed: number;
}

const RECIPES: Record<string, { label: string; wave: (i: number) => Wave }> = {
    // Frequencies that never coincide, so it takes very long to repeat
    water: { label: 'Water', wave: (i) => ({ amplitude: 0.62 * 0.68 ** i, frequency: 0.8 * 1.62 ** i, speed: 1.6 / (1 + i * 0.35) }) },
    square: { label: 'A square', wave: (i) => ({ amplitude: 4 / Math.PI / (2 * i + 1), frequency: 2 * i + 1, speed: 0 }) },
    saw: { label: 'A saw', wave: (i) => ({ amplitude: ((i % 2 ? -1 : 1) * 2) / Math.PI / (i + 1), frequency: i + 1, speed: 0 }) }
};

/** Several waves, and their sum. */
export function AddFigure() {
    const clock = useClock();
    const [recipe, setRecipe] = useState('water');
    const [count, setCount] = useState(3);
    const waves = Array.from({ length: count }, (_, i) => RECIPES[recipe].wave(i));
    const value = ({ amplitude, frequency, speed }: Wave, x: number) => amplitude * Math.sin(TAU * frequency * x - speed * clock.time);

    return (
        <>
            <svg ref={clock.watch} viewBox="0 0 480 220" className="block w-full border-t">
                <PlotFrame plot={PLOT} />
                {waves.map((wave, i) => (
                    <polyline key={i} points={curveOf(PLOT, (x) => value(wave, x), 240)} fill="none" stroke={LIGHT} strokeWidth={1.25} opacity={0.5} />
                ))}
                <polyline points={curveOf(PLOT, (x) => waves.reduce((sum, wave) => sum + value(wave, x), 0), 480)} fill="none" stroke={C} strokeWidth={3.5} strokeLinejoin="round" />
            </svg>
            <Controls>
                <ToggleGroup type="single" variant="outline" spacing={0} aria-label="What to build" value={recipe} onValueChange={(to) => to && setRecipe(to)}>
                    {Object.entries(RECIPES).map(([id, { label }]) => (
                        <ToggleGroupItem key={id} value={id} className="px-3! text-muted-foreground data-[state=on]:font-semibold data-[state=on]:text-foreground">
                            {label}
                        </ToggleGroupItem>
                    ))}
                </ToggleGroup>
                <Control name="How many waves" label="How many waves" value={count} text={String(count)} min={1} max={MOST} step={1} onChange={setCount} />
                {recipe === 'water' && <PlayButton clock={clock} />}
            </Controls>
        </>
    );
}
