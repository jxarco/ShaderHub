import { useCallback, useSyncExternalStore } from 'react';
import type { Engine } from '@/engine/engine';
import type { Player } from '@/engine/inputs';
import type { Channel } from '@/format/project';

/** The sound or the video of a channel. Draws again when it starts, stops or gets muted. */
export function usePlayer(engine: Engine | null, channel: Channel): Player | null {
    const subscribe = useCallback((listener: () => void) => engine?.inputs.subscribe(listener) ?? (() => {}), [engine]);
    const read = () => engine?.inputs.player(channel) ?? null;
    useSyncExternalStore(subscribe, () => {
        const player = read();
        return player ? `${player.playing} ${player.muted}` : '';
    });
    return read();
}

/** Whether something waits for a click to play. */
export function useBlocked(engine: Engine | null): boolean {
    const subscribe = useCallback((listener: () => void) => engine?.inputs.subscribe(listener) ?? (() => {}), [engine]);
    return useSyncExternalStore(subscribe, () => engine?.inputs.blocked ?? false);
}
