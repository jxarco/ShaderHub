/** Which files are useful to import a graph. Apart from the rest, because the page that receives them does not need more. */

export interface UnityFile {
    path: string;
    data: Blob;
}

export const GRAPH = /\.shadergraph$/i;
export const SUBGRAPH = /\.shadersubgraph$/i;
export const CODE = /\.(hlsl|cginc|cg)$/i;
/** What browsers can open. */
export const IMAGE = /\.(png|jpe?g|webp|gif|bmp|avif)$/i;
/** Images of Unity that they cannot. */
export const OTHER_IMAGE = /\.(tga|psd|tiff?|exr|hdr|dds)$/i;
export const PACKAGE = /\.unitypackage$/i;
/** Extensions to offer when choosing files. */
export const ACCEPTED = '.shadergraph,.shadersubgraph,.hlsl,.cginc,.meta,.unitypackage,.png,.jpg,.jpeg,.webp';

export const isUnityFile = (path: string) => [GRAPH, SUBGRAPH, CODE, IMAGE, OTHER_IMAGE, PACKAGE, /\.meta$/i].some((kind) => kind.test(path));
