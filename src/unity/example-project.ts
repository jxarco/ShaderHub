import { createLibrary, importGraph, noFiles } from '@/format/unity';
import { readGraph } from '@/format/unity/graph';
import { builtinAsset, type Language, type Project } from '@/format/project';
import type { Example } from './examples';

/** An example, translated now like any other graph. */
export async function exampleProject({ name, copyright, repository, load, look }: Example, language: Language): Promise<Project> {
    const { default: text } = await load();
    const picture = () => (look.image ? { asset: builtinAsset(look.image), colors: true } : null);
    const { project } = importGraph({ graph: readGraph(text), name, language, library: createLibrary(noFiles()), picture });
    for (const pass of project.passes) {
        if (look.model && pass.type === 'mesh') pass.model = look.model;
        for (const uniform of pass.uniforms ?? []) uniform.value = look.uniforms?.[uniform.name] ?? uniform.value;
        // Whoever reads or remixes it should know where it comes from
        if (pass.code.includes('from Unity Shader Graph')) pass.code = pass.code.replace('\n', `\n// ${copyright}, MIT license: https://github.com/${repository}\n`);
    }
    return project;
}
