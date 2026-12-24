import { Pause, Play, SkipBack, Volume2, VolumeX } from 'lucide-react';
import { IconButton } from '@/components/icon-button';
import type { Engine } from '@/engine/engine';
import type { Channel } from '@/format/project';
import { usePlayer } from '@/hooks/use-player';

/** Play, rewind and mute, for a channel with a sound or a video. A microphone and a webcam have nothing to control. */
export function MediaControls({ engine, channel }: { engine: Engine | null; channel: Channel }) {
    const player = usePlayer(engine, channel);
    if (!player || player.live) return null;
    const { kind, playing, muted } = player;
    return (
        <span className="flex shrink-0">
            <IconButton size="icon-sm" label={playing ? `Pause the ${kind}` : `Play the ${kind}`} onClick={() => (playing ? player.pause() : void player.play())}>
                {playing ? <Pause /> : <Play />}
            </IconButton>
            <IconButton size="icon-sm" label={`Start the ${kind} again`} onClick={() => player.rewind()}>
                <SkipBack />
            </IconButton>
            <IconButton size="icon-sm" label={muted ? 'Turn the sound on' : 'Mute'} onClick={() => player.mute(!muted)}>
                {muted ? <VolumeX /> : <Volume2 />}
            </IconButton>
        </span>
    );
}
