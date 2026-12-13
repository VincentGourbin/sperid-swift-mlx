// TexturedWriters.swift - a PolyMesh with UVs and baked textures as GLB, USDZ (quads kept) and OBJ + MTL (quads kept)
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

extension RGBAImage {
    func pngData(linear: Bool = false) throws -> Data {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("idol-\(UUID()).png")
        defer { try? FileManager.default.removeItem(at: url) }
        try writePNG(to: url, opaque: true, linear: linear)
        return try Data(contentsOf: url)
    }
}

public enum TexturedGLBWriter {
    /// glTF wants one vertex per (position, UV) pair: every UV vertex becomes a vertex (its position, normal,
    /// tangent); texture coordinates flip to glTF's top-left origin; quads are split in two.
    public static func data(_ mesh: PolyMesh, roughness: Float = 1) throws -> Data {
        precondition(!mesh.faceUVs.isEmpty && mesh.tangents.count == mesh.uvs.count, "unwrap and bake first")
        var owner = [Int32](repeating: 0, count: mesh.uvs.count)
        for (f, q) in mesh.faces.enumerated() { for k in 0..<PolyMesh.corners(q) { owner[Int(mesh.faceUVs[f][k])] = q[k] } }
        let positions = owner.flatMap { i -> [Float] in let p = mesh.positions[Int(i)]; return [p.x, p.y, p.z] }
        let normals = owner.flatMap { i -> [Float] in let n = mesh.normals[Int(i)]; return [n.x, n.y, n.z] }
        let tangents = mesh.tangents.flatMap { [$0.x, $0.y, $0.z, $0.w] }
        let uv = mesh.uvs.flatMap { [$0.x, 1 - $0.y] }
        var indices: [UInt32] = []
        for u in mesh.faceUVs {
            indices += [UInt32(u.x), UInt32(u.y), UInt32(u.z)]
            if u.w >= 0 { indices += [UInt32(u.x), UInt32(u.z), UInt32(u.w)] }
        }
        var bin = Data(), views: [[String: Any]] = []
        func append(_ d: Data, target: Int?) {
            var v: [String: Any] = ["buffer": 0, "byteOffset": bin.count, "byteLength": d.count]
            if let target { v["target"] = target }
            views.append(v); bin.append(d)
            while bin.count % 4 != 0 { bin.append(0) }
        }
        func raw<T>(_ a: [T]) -> Data { a.withUnsafeBytes { Data($0) } }
        append(raw(positions), target: 34962); append(raw(normals), target: 34962)
        append(raw(tangents), target: 34962); append(raw(uv), target: 34962)
        append(raw(indices), target: 34963)
        var images: [[String: Any]] = [], textures: [[String: Any]] = []
        var material: [String: Any] = ["name": "baked", "doubleSided": false,
                                       "pbrMetallicRoughness": ["metallicFactor": 0, "roughnessFactor": roughness] as [String: Any]]
        if let c = mesh.baseColor {
            append(try c.pngData(), target: nil)
            images.append(["bufferView": views.count - 1, "mimeType": "image/png"]); textures.append(["source": images.count - 1, "sampler": 0])
            material["pbrMetallicRoughness"] = ["metallicFactor": 0, "roughnessFactor": roughness, "baseColorTexture": ["index": textures.count - 1]] as [String: Any]
        }
        if let n = mesh.normalMap {
            append(try n.pngData(linear: true), target: nil)
            images.append(["bufferView": views.count - 1, "mimeType": "image/png"]); textures.append(["source": images.count - 1, "sampler": 0])
            material["normalTexture"] = ["index": textures.count - 1]
        }
        let (lo, hi) = mesh.bounds
        var json: [String: Any] = [
            "asset": ["version": "2.0", "generator": "sperid-swift-mlx (Idol)"],
            "scene": 0, "scenes": [["nodes": [0]]], "nodes": [["mesh": 0, "name": "Idol"]],
            "meshes": [["name": "Idol", "primitives": [[
                "attributes": ["POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3], "indices": 4, "material": 0, "mode": 4,
            ]]]],
            "materials": [material],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": views,
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": owner.count, "type": "VEC3", "min": [lo.x, lo.y, lo.z], "max": [hi.x, hi.y, hi.z]],
                ["bufferView": 1, "componentType": 5126, "count": owner.count, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5126, "count": owner.count, "type": "VEC4"],
                ["bufferView": 3, "componentType": 5126, "count": owner.count, "type": "VEC2"],
                ["bufferView": 4, "componentType": 5125, "count": indices.count, "type": "SCALAR"],
            ],
        ]
        if !images.isEmpty {
            json["images"] = images; json["textures"] = textures
            json["samplers"] = [["magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071]]
        }
        var jsonData = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        while jsonData.count % 4 != 0 { jsonData.append(0x20) }
        var out = Data()
        func u32(_ v: Int) { var x = UInt32(v).littleEndian; out.append(Data(bytes: &x, count: 4)) }
        u32(0x4654_6C67); u32(2); u32(12 + 8 + jsonData.count + 8 + bin.count)
        u32(jsonData.count); u32(0x4E4F_534A); out.append(jsonData)
        u32(bin.count); u32(0x004E_4942); out.append(bin)
        return out
    }

    public static func write(_ mesh: PolyMesh, to url: URL, roughness: Float = 1) throws {
        try data(mesh, roughness: roughness).write(to: url, options: .atomic)
    }
}

public enum TexturedUSDZWriter {
    /// Welded points, faces of 3 or 4 corners, indexed face-varying UVs, colour (sRGB) and normal (raw) maps.
    /// `roughness`: 1 matte (default), ~0.3-0.5 glazed or varnished.
    public static func write(_ mesh: PolyMesh, to url: URL, metersPerUnit: Double = 1, roughness: Float = 1) throws {
        precondition(!mesh.faceUVs.isEmpty, "unwrap first")
        func f3(_ v: [SIMD3<Float>]) -> String { v.map { String(format: "(%.6g,%.6g,%.6g)", $0.x, $0.y, $0.z) }.joined(separator: ",") }
        let counts = mesh.faces.map { String(PolyMesh.corners($0)) }.joined(separator: ",")
        let indices = mesh.faces.map { q in (0..<PolyMesh.corners(q)).map { String(q[$0]) }.joined(separator: ",") }.joined(separator: ",")
        let stIndices = zip(mesh.faces, mesh.faceUVs).map { q, u in (0..<PolyMesh.corners(q)).map { String(u[$0]) }.joined(separator: ",") }.joined(separator: ",")
        let st = mesh.uvs.map { String(format: "(%.6g,%.6g)", $0.x, $0.y) }.joined(separator: ",")
        var files: [(String, Data)] = []
        var shading = ""
        if let c = mesh.baseColor {
            files.append(("color.png", try c.pngData()))
            shading += """
                    color3f inputs:diffuseColor.connect = </Object/Material/Color.outputs:rgb>

            """
        }
        if let n = mesh.normalMap {
            files.append(("normal.png", try n.pngData(linear: true)))
            shading += """
                    normal3f inputs:normal.connect = </Object/Material/Normal.outputs:rgb>

            """
        }
        func texture(_ name: String, _ file: String, _ space: String, _ extra: String) -> String {
            """
                    def Shader "\(name)"
                    {
                        uniform token info:id = "UsdUVTexture"
                        asset inputs:file = @\(file)@
                        token inputs:sourceColorSpace = "\(space)"
                        float2 inputs:st.connect = </Object/Material/St.outputs:result>
                        token inputs:wrapS = "clamp"
                        token inputs:wrapT = "clamp"
            \(extra)            float3 outputs:rgb
                    }

            """
        }
        var shaders = ""
        if mesh.baseColor != nil { shaders += texture("Color", "color.png", "sRGB", "") }
        if mesh.normalMap != nil {
            shaders += texture("Normal", "normal.png", "raw", "            float4 inputs:scale = (2, 2, 2, 1)\n            float4 inputs:bias = (-1, -1, -1, 0)\n")
        }
        let usda = """
        #usda 1.0
        (
            defaultPrim = "Object"
            metersPerUnit = \(metersPerUnit)
            upAxis = "Y"
            doc = "Generated by sperid-swift-mlx (speridlabs/idol)"
        )

        def Xform "Object" (
            kind = "component"
        )
        {
            def Mesh "Mesh" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            )
            {
                uniform bool doubleSided = 0
                int[] faceVertexCounts = [\(counts)]
                int[] faceVertexIndices = [\(indices)]
                rel material:binding = </Object/Material>
                normal3f[] normals = [\(f3(mesh.normals))] (
                    interpolation = "vertex"
                )
                point3f[] points = [\(f3(mesh.positions))]
                texCoord2f[] primvars:st = [\(st)] (
                    interpolation = "faceVarying"
                )
                int[] primvars:st:indices = [\(stIndices)]
                uniform token subdivisionScheme = "none"
            }

            def Material "Material"
            {
                token outputs:surface.connect = </Object/Material/Surface.outputs:surface>

                def Shader "Surface"
                {
                    uniform token info:id = "UsdPreviewSurface"
        \(shading)            float inputs:metallic = 0
                    float inputs:roughness = \(String(format: "%g", roughness))
                    token outputs:surface
                }

        \(shaders)        def Shader "St"
                {
                    uniform token info:id = "UsdPrimvarReader_float2"
                    string inputs:varname = "st"
                    float2 outputs:result
                }
            }
        }

        """
        try USDZip.write([("Object.usda", Data(usda.utf8))] + files, to: url)
    }
}

public enum OBJWriter {
    /// Wavefront OBJ (+ MTL and PNGs next to it when textured): welded positions, faces of 3 or 4 corners as they
    /// are (quads stay quads for rigging and retopology tools), vertex colours as `v x y z r g b` when there is
    /// no texture (colour 3D printers read them).
    public static func write(_ mesh: PolyMesh, to url: URL) throws {
        let base = url.deletingPathExtension().lastPathComponent, dir = url.deletingLastPathComponent()
        var s = "# sperid-swift-mlx (Idol)\n"
        let textured = !mesh.faceUVs.isEmpty && mesh.baseColor != nil
        if textured { s += "mtllib \(base).mtl\nusemtl baked\n" }
        let colored = !textured && mesh.colors.count == mesh.positions.count
        for (i, p) in mesh.positions.enumerated() {
            s += colored ? String(format: "v %.6g %.6g %.6g %.4f %.4f %.4f\n", p.x, p.y, p.z, mesh.colors[i].x, mesh.colors[i].y, mesh.colors[i].z)
                         : String(format: "v %.6g %.6g %.6g\n", p.x, p.y, p.z)
        }
        for n in mesh.normals { s += String(format: "vn %.5g %.5g %.5g\n", n.x, n.y, n.z) }
        if textured { for t in mesh.uvs { s += String(format: "vt %.6g %.6g\n", t.x, t.y) } }
        let hasNormals = mesh.normals.count == mesh.positions.count
        for (f, q) in mesh.faces.enumerated() {
            s += "f"
            for k in 0..<PolyMesh.corners(q) {
                let v = q[k] + 1
                if textured { s += hasNormals ? " \(v)/\(mesh.faceUVs[f][k] + 1)/\(v)" : " \(v)/\(mesh.faceUVs[f][k] + 1)" }
                else { s += hasNormals ? " \(v)//\(v)" : " \(v)" }
            }
            s += "\n"
        }
        try Data(s.utf8).write(to: url, options: .atomic)
        guard textured else { return }
        var mtl = "newmtl baked\nKd 1 1 1\nKs 0 0 0\nmap_Kd \(base)_color.png\n"
        try mesh.baseColor?.writePNG(to: dir.appendingPathComponent("\(base)_color.png"), opaque: true)
        if let n = mesh.normalMap {
            try n.writePNG(to: dir.appendingPathComponent("\(base)_normal.png"), opaque: true, linear: true)
            mtl += "map_Bump -bm 1 \(base)_normal.png\n"
        }
        try Data(mtl.utf8).write(to: dir.appendingPathComponent("\(base).mtl"), options: .atomic)
    }
}
