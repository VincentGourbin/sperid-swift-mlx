// FluxVAEKeys.swift - FLUX.2 VAE encoder tensor names: Black Forest Labs' layout → diffusers'
// Copyright 2026 Vincent Gourbin

import Foundation

/// `FLUX.2-small-decoder` names its tensors as BFL's own code does (`encoder.down.0.block.1.conv1`); the modules
/// here follow diffusers (`encoder.down_blocks.0.resnets.1.conv1`).
enum FluxVAEKeys {
    /// The diffusers name of an encoder tensor; names already in that layout, and the decoder's, are unchanged.
    static func diffusers(_ name: String) -> String {
        let parts = name.split(separator: ".").map(String.init)
        guard parts.count >= 3, parts[0] == "encoder" else { return name }
        let mapped: [String]
        switch parts[1] {
        case "quant_conv":
            mapped = ["quant_conv"] + parts[2...]
        case "norm_out":
            mapped = ["encoder", "conv_norm_out"] + parts[2...]
        case "down" where parts.count >= 6 && parts[3] == "block":
            mapped = ["encoder", "down_blocks", parts[2], "resnets", parts[4]]
                + parts[5...].map { $0 == "nin_shortcut" ? "conv_shortcut" : $0 }
        case "down" where parts.count >= 5 && parts[3] == "downsample":
            mapped = ["encoder", "down_blocks", parts[2], "downsamplers", "0"] + parts[4...]
        case "mid" where parts[2] == "block_1" || parts[2] == "block_2":
            mapped = ["encoder", "mid_block", "resnets", parts[2] == "block_1" ? "0" : "1"] + parts[3...]
        case "mid" where parts[2] == "attn_1" && parts.count >= 5:
            guard let module = attention[parts[3]] else { return name }
            mapped = ["encoder", "mid_block", "attentions", "0", module] + parts[4...]
        default:
            return name
        }
        return mapped.joined(separator: ".")
    }

    private static let attention = ["norm": "group_norm", "q": "to_q", "k": "to_k", "v": "to_v", "proj_out": "to_out.0"]
}
