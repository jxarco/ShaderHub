import { useState } from 'react';
import { toast } from 'sonner';
import { LivePicture } from '@/components/live-picture';
import type { Language } from '@/format/project';
import { useLivePreview } from '@/hooks/use-live-preview';
import { useOpenProject } from '@/hooks/use-open-project';
import { exampleProject } from './example-project';
import { EXAMPLES, type Example } from './examples';

/** Graphs to try the import without having one. */
export function ExampleCards({ language }: { language: Language }) {
    return (
        <section aria-labelledby="examples" className="grid gap-3">
            <h3 id="examples" className="font-medium">
                Or try one of these
            </h3>
            <ul className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {EXAMPLES.map((example) => (
                    <ExampleCard key={example.name} example={example} language={language} />
                ))}
            </ul>
        </section>
    );
}

function ExampleCard({ example, language }: { example: Example; language: Language }) {
    const { active, handlers } = useLivePreview();
    const openProject = useOpenProject();
    const [opening, setOpening] = useState(false);
    const open = async () => {
        setOpening(true);
        try {
            openProject(await exampleProject(example, language), { reuse: true });
        } catch (error) {
            console.error(error);
            toast.error(`${example.name} could not be opened`, { description: 'Check your connection and try again.' });
        }
        setOpening(false);
    };
    return (
        <li {...handlers}>
            <button type="button" disabled={opening} onClick={() => void open()} className="group grid w-full gap-2 rounded-xl text-left outline-none focus-visible:ring-3 focus-visible:ring-ring/50">
                <LivePicture picture={example.picture} active={active} load={() => exampleProject(example, language)} />
                <span className="min-w-0">
                    <span className="block truncate font-medium group-hover:underline group-hover:underline-offset-4">{example.name}</span>
                    <span className="block truncate text-sm text-muted-foreground">{example.author}</span>
                </span>
            </button>
        </li>
    );
}
