import { useCallback } from 'react';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar';
import { findShaderPicture } from '@/data/community';
import { initials, readAvatar } from '@/data/profiles';
import { useRequest } from '@/hooks/use-request';

/** Decorative: the name is always next to it. */
export function UserAvatar({ name, picture, className, textClassName }: { name: string; picture: string | null; className?: string; textClassName?: string }) {
    const choice = picture ? readAvatar(picture) : null;
    const shaderId = choice?.kind === 'shader' ? choice.shaderId : null;
    // The picture of a shader has another address every time it is saved
    const { data: shaderPicture } = useRequest(useCallback(async () => shaderId && findShaderPicture(shaderId), [shaderId]));
    const address = shaderId ? shaderPicture : picture;
    return (
        <Avatar aria-hidden className={className}>
            {/* Pictures can come from other sites, which do not need to know the page they are shown on */}
            {address && <AvatarImage src={address} alt="" referrerPolicy="no-referrer" />}
            <AvatarFallback className={textClassName}>{initials(name)}</AvatarFallback>
        </Avatar>
    );
}
