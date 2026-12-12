const value = process.env.MEDVERIFY_BACKEND_URL?.trim();

if (!value) {
    throw new Error("Set MEDVERIFY_BACKEND_URL to the public HTTPS origin of the MedVerify Space.");
}

const backend = new URL(value);
if (backend.protocol !== "https:" || backend.pathname !== "/" || backend.search
    || backend.hash || backend.username || backend.password) {
    throw new Error("MEDVERIFY_BACKEND_URL must be an HTTPS origin without a path, query, or credentials.");
}

export const config = {
    framework: null,
    outputDirectory: "public",
    rewrites: [{ source: "/:path*", destination: `${backend.origin}/:path*` }],
};
