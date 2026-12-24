import { Link } from 'react-router';
import { Button } from '@/components/ui/button';

interface Props {
    title: string;
    text: string;
    action: { to: string; label: string };
}

/** A page with nothing to show yet, and somewhere better to go. */
export function NoticePage({ title, text, action }: Props) {
    return (
        <main className="grid justify-items-center gap-4 px-4 py-24 text-center">
            <title>{`${title} - ShaderHub`}</title>
            <div>
                <h1 className="text-xl font-semibold">{title}</h1>
                <p className="mt-1 max-w-md text-muted-foreground">{text}</p>
            </div>
            <Button asChild size="lg" className="px-3.5">
                <Link to={action.to}>{action.label}</Link>
            </Button>
        </main>
    );
}
