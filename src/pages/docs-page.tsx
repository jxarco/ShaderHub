import { useMemo } from 'react';
import { LanguageToggle } from '@/components/language-toggle';
import { DocsLanguage } from '@/docs/blocks';
import type { Section } from '@/docs/contents';
import { DocsLayout } from '@/docs/docs-layout';
import { COMMUNITY } from '@/docs/guide-community';
import { IMPORTING } from '@/docs/guide-import';
import { INPUTS } from '@/docs/guide-inputs';
import { PASSES } from '@/docs/guide-passes';
import { START } from '@/docs/guide-start';
import { TOOLS } from '@/docs/guide-tools';
import { useLanguage } from '@/hooks/use-language';

const SECTIONS: Section[] = [START, PASSES, INPUTS, TOOLS, IMPORTING, COMMUNITY];

export function DocsPage() {
    const { language, setLanguage } = useLanguage();
    return (
        <DocsLanguage value={useMemo(() => ({ language, setLanguage }), [language, setLanguage])}>
            <DocsLayout
                title="Guide"
                intro={<p>How ShaderHub works: what a pass can do, what it can read, and how to see what your code is doing. The chapters marked as soon describe what is not here yet.</p>}
                controls={<LanguageToggle language={language} onChange={setLanguage} />}
                sections={SECTIONS}
            />
        </DocsLanguage>
    );
}
