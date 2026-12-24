import { cn } from '@/lib/utils';

const TEETH = [0, 45, 90, 135, 180, 225, 270, 315];
const MOVES = 'transition-all duration-300 ease-in-out motion-reduce:transition-none';

/** A gear that turns into a cross: the ring closes, four teeth reach the center and the other four hide in it. */
export function SettingsIcon({ open }: { open: boolean }) {
    const circle = cn(MOVES, 'origin-center', open && 'scale-0');
    return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" aria-hidden className={cn(MOVES, 'size-4.5', open && 'rotate-90')}>
            <circle cx={12} cy={12} r={7} className={circle} />
            <circle cx={12} cy={12} r={2.5} className={circle} />
            {TEETH.map((angle) => {
                // Every line starts at the center, and the dash is the part of it that shows
                const [length, start, width] = !open ? [1.2, 8.2, 3] : angle % 90 ? [8.5, 0, 2] : [0, 0, 2];
                return <path key={angle} d="M12 12V2" transform={`rotate(${angle} 12 12)`} className={MOVES} style={{ strokeDasharray: `${length} 30`, strokeDashoffset: -start, strokeWidth: width }} />;
            })}
        </svg>
    );
}
