import type { ReactNode } from 'react';
import { Button } from '@/components/ui/button';

interface Props {
    title: string;
    text?: string;
    action?: { label: string; onClick: () => void };
    children?: ReactNode;
}

/** In place of a list with nothing to show. */
export function Message({ title, text, action, children }: Props) {
    return (
        <div className="grid justify-items-center gap-4 py-20 text-center">
            <div>
                <p className="font-medium">{title}</p>
                {text && <p className="mt-1 text-muted-foreground">{text}</p>}
            </div>
            {action && (
                <Button variant="outline" onClick={action.onClick}>
                    {action.label}
                </Button>
            )}
            {children}
        </div>
    );
}

export function LoadFailed({ onRetry }: { onRetry: () => void }) {
    return <Message title="The shaders could not be loaded" text="Check your connection, or try again in a moment." action={{ label: 'Try again', onClick: onRetry }} />;
}
