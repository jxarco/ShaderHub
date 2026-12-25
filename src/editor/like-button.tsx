import { Heart } from 'lucide-react';
import { useState } from 'react';
import { toast } from 'sonner';
import { SignInDialog } from '@/components/sign-in-dialog';
import { Toggle } from '@/components/ui/toggle';
import { accountProblem } from '@/data/account';
import type { CommunityShader } from '@/data/community';
import { useLike } from '@/hooks/use-like';
import { useSession } from '@/hooks/use-session';
import { cn } from '@/lib/utils';

export function LikeButton({ shader }: { shader: CommunityShader }) {
    const { status } = useSession();
    const [signingIn, setSigningIn] = useState(false);
    const { liked, likes, toggle } = useLike(shader, (error) => toast.error('Your like could not be saved', { description: accountProblem(error, 'save') }));
    return (
        <>
            <Toggle
                size="sm"
                pressed={liked === true}
                aria-label={`Like, ${likes} ${likes === 1 ? 'person likes' : 'people like'} it`}
                className="shrink-0 text-muted-foreground tabular-nums data-[state=on]:bg-transparent data-[state=on]:text-foreground"
                onPressedChange={() => (status === 'out' ? setSigningIn(true) : void toggle())}
            >
                <Heart className={cn(liked && 'fill-current')} /> {likes}
            </Toggle>
            <SignInDialog open={signingIn} onOpenChange={setSigningIn} />
        </>
    );
}
