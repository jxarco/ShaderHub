import { useEffect, useState } from 'react';
import { imageUrl, loadImage } from '@/data/images';
import type { Channel } from '@/format/project';

/** The images of this browser that some channels read, ready to show. */
export function useLocalImages(channels: Channel[]): { asset: string; name: string; url: string }[] {
    const assets = [...new Set(channels.flatMap((channel) => (channel?.kind === 'texture' && channel.asset.startsWith('local:') ? [channel.asset] : [])))].join(' ');
    // They stay in the list after changing a channel, to be able to go back
    const [images, setImages] = useState<{ asset: string; name: string; url: string }[]>([]);
    useEffect(() => {
        if (!assets) return;
        let stale = false;
        const load = async (asset: string) => {
            const image = await loadImage(asset);
            return image && { asset, name: image.name, url: await imageUrl(asset) };
        };
        Promise.all(assets.split(' ').map(load)).then(
            (found) => {
                if (stale) return;
                const loaded = found.filter((image) => image !== null);
                setImages((before) => [...before.filter(({ asset }) => !loaded.some((image) => image.asset === asset)), ...loaded]);
            },
            () => {}
        );
        return () => {
            stale = true;
        };
    }, [assets]);
    return images;
}
