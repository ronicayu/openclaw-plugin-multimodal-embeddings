import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";
import {
  fetchRemoteEmbeddingVectors,
  resolveEmbeddingEndpointUrl,
  resolveRemoteEmbeddingClient,
  sanitizeEmbeddingCacheHeaders,
} from "openclaw/plugin-sdk/memory-core-host-engine-embeddings";
import { parsePluginSettings, resolveModelSettings, type PluginSettings } from "./config.js";
import { prepareMedia } from "./media.js";
import { createMediaSearchTool, TOOL_NAME } from "./media-search.js";
import { chatMessagesBody, embeddingsBody, checkVectors, mediaParts, planRequests, type EmbeddingInput, type Role } from "./request.js";

const PLUGIN_ID = "multimodal-embeddings";
const PROVIDER_ID = "multimodal-embeddings";
const DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1";

type CallOptions = { signal?: AbortSignal; inputType?: string };
type CreateOptions = { model: string; config: unknown; remote?: { baseUrl?: string } };

const normalizeModel = (model: string) => model.trim();

function createProvider(settings: PluginSettings) {
  return async (options: CreateOptions) => {
    const model = normalizeModel(options.model);
    if (!model) throw new Error(`${PROVIDER_ID}: set memory.search.model to the model id your server serves`);
    const client = await resolveRemoteEmbeddingClient({
      provider: PROVIDER_ID,
      options,
      defaultBaseUrl: DEFAULT_BASE_URL,
      normalizeModel,
    });
    const modelSettings = resolveModelSettings(settings, model);
    const url = resolveEmbeddingEndpointUrl(client.baseUrl, "embeddings");

    const embedMany = async (inputs: EmbeddingInput[], role: Role, signal?: AbortSignal): Promise<number[][]> => {
      const out: number[][] = [];
      for (let i = 0; i < inputs.length; i += settings.batchSize) {
        const slice = inputs.slice(i, i + settings.batchSize);
        const media = await Promise.all(
          slice.map((input) => Promise.all(mediaParts(input).map((part) => prepareMedia(part, settings)))),
        );
        const built = embeddingsBody(client.model, slice, role, modelSettings, media);
        const post = (requestBody: { model: string } & Record<string, unknown>) =>
          fetchRemoteEmbeddingVectors({
            url,
            headers: client.headers,
            ssrfPolicy: client.ssrfPolicy,
            signal,
            body: requestBody as { model: string; input: unknown[] },
            errorPrefix: `${PROVIDER_ID} embeddings`,
          });
        const vectors: number[][] = new Array(slice.length);
        if ("items" in built) {
          out.push(...checkVectors(await post(built), slice.length, modelSettings.dimensions));
          continue;
        }
        const body = built.input;
        const plan = planRequests(slice, modelSettings.mediaFormat);
        if (plan.batched.length > 0) {
          const batch = await post({ model: client.model, input: plan.batched.map((j) => body[j]) });
          checkVectors(batch, plan.batched.length).forEach((v, k) => (vectors[plan.batched[k]] = v));
        }
        for (const j of plan.single) {
          vectors[j] = checkVectors(await post(chatMessagesBody(client.model, body[j])), 1)[0];
        }
        out.push(...checkVectors(vectors, slice.length, modelSettings.dimensions));
      }
      return out;
    };

    const roleOf = (callOptions?: CallOptions): Role => (callOptions?.inputType === "query" ? "query" : "document");

    return {
      provider: {
        id: PROVIDER_ID,
        model: client.model,
        ...(modelSettings.dimensions ? { dimensions: modelSettings.dimensions } : {}),
        embed: async (input: EmbeddingInput, callOptions?: CallOptions) =>
          (await embedMany([input], roleOf(callOptions), callOptions?.signal))[0] ?? [],
        embedBatch: async (inputs: EmbeddingInput[], callOptions?: CallOptions) =>
          await embedMany(inputs, roleOf(callOptions), callOptions?.signal),
      },
      runtime: {
        id: PROVIDER_ID,
        // Anything that changes the vectors belongs here, so a change makes memory ask for a reindex.
        cacheKeyData: {
          provider: PROVIDER_ID,
          baseUrl: client.baseUrl,
          model: client.model,
          queryPrefix: modelSettings.queryPrefix,
          documentPrefix: modelSettings.documentPrefix,
          mediaLabel: modelSettings.mediaLabel,
          mediaFormat: modelSettings.mediaFormat,
          dimensions: modelSettings.dimensions ?? null,
          headers: sanitizeEmbeddingCacheHeaders(client.headers, ["authorization"]),
        },
      },
    };
  };
}

export default definePluginEntry({
  id: PLUGIN_ID,
  name: "Multimodal Embeddings (OpenAI-compatible)",
  description:
    "Memory embedding provider for OpenAI-compatible /v1/embeddings servers, with image and audio indexing for multimodal models.",
  register(api) {
    const settings = parsePluginSettings(api.pluginConfig);
    const adapter = {
      id: PROVIDER_ID,
      transport: "remote" as const,
      normalizeModel: (options: { model: string }) => normalizeModel(options.model),
      // memory-core only allows memory.search.multimodal when this returns true for the model.
      supportsMultimodalEmbeddings: ({ model }: { model: string }) =>
        resolveModelSettings(settings, normalizeModel(model)).modalities.length > 0,
      create: createProvider(settings),
    };
    api.registerEmbeddingProvider(adapter as unknown as Parameters<typeof api.registerEmbeddingProvider>[0]);

    // Embeds the query exactly as memory embeds this agent's queries (same endpoint, model, prefix).
    const embedQuery = async (search: { model?: string; remote?: unknown }, config: unknown, query: string) => {
      const { provider } = await createProvider(settings)({
        model: search.model ?? "",
        config,
        remote: search.remote as CreateOptions["remote"],
      });
      return await provider.embed(query, { inputType: "query" });
    };
    api.registerTool(
      ((ctx: Parameters<typeof createMediaSearchTool>[0]) =>
        createMediaSearchTool(ctx, PROVIDER_ID, embedQuery, settings.mediaSearchToolMode === "direct")) as unknown as Parameters<typeof api.registerTool>[0],
      { name: TOOL_NAME },
    );
  },
});
