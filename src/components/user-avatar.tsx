import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar';
import { initials } from '@/data/profiles';

/** Decorative: the name is always next to it. */
export function UserAvatar({ name, picture, className, textClassName }: { name: string; picture: string | null; className?: string; textClassName?: string }) {
    return (
        <Avatar aria-hidden className={className}>
            {/* Pictures come from other sites, which do not need to know the page they are shown on */}
            {picture && <AvatarImage src={picture} alt="" referrerPolicy="no-referrer" />}
            <AvatarFallback className={textClassName}>{initials(name)}</AvatarFallback>
        </Avatar>
    );
}
