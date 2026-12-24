import { Box, Layers, Monitor, RefreshCw, type LucideIcon } from 'lucide-react';
import { LanguageToggle } from '@/components/language-toggle';
import { createProject, TEMPLATES, type TemplateId } from '@/format/templates';
import { useLanguage } from '@/hooks/use-language';
import { useOpenProject } from '@/hooks/use-open-project';

const ICONS: Record<TemplateId, LucideIcon> = { fullscreen: Monitor, mesh: Box, post: Layers, feedback: RefreshCw };

export function NewPage() {
    const { language, setLanguage } = useLanguage();
    const open = useOpenProject();

    return (
        <main className="mx-auto flex max-w-5xl flex-col gap-6 px-4 py-10 sm:px-8">
            <title>New shader - ShaderHub</title>
            <div className="flex flex-wrap items-center justify-between gap-4">
                <h1 className="text-3xl font-semibold tracking-tight">New shader</h1>
                <LanguageToggle language={language} onChange={setLanguage} />
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
                {(Object.keys(TEMPLATES) as TemplateId[]).map((template) => {
                    const Icon = ICONS[template];
                    const { title, description } = TEMPLATES[template];
                    return (
                        <button
                            key={template}
                            type="button"
                            onClick={() => open(createProject(template, language))}
                            className="flex items-start gap-3.5 rounded-xl border bg-card p-4.5 text-left transition-colors outline-none hover:bg-secondary focus-visible:ring-3 focus-visible:ring-ring/50"
                        >
                            <Icon className="mt-0.5 size-5 shrink-0" />
                            <span>
                                <span className="block font-medium">{title}</span>
                                <span className="text-sm text-muted-foreground">{description}</span>
                            </span>
                        </button>
                    );
                })}
            </div>
        </main>
    );
}
