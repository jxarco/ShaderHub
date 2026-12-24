import { expect, test } from 'vitest';
import { exampleProject } from './example-project';
import { EXAMPLES } from './examples';

test.each(EXAMPLES)('$name', async (example) => {
    for (const language of ['wgsl', 'glsl'] as const) {
        const project = await exampleProject(example, language);
        const main = project.passes.find(({ code }) => code.includes(example.copyright))!;
        expect(main.model).toBe(example.look.model);
        // A value with a wrong name would do nothing
        const values = Object.fromEntries((main.uniforms ?? []).map(({ name, value }) => [name, value]));
        expect(values).toMatchObject(example.look.uniforms ?? {});
    }
});
