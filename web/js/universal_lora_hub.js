// Lightweight ComfyUI frontend helper for Universal LoRA Hub.
// Adds clean visual preset tinting and concise tooltips without altering core graph behavior.
import { app } from "../../scripts/app.js";

const PRESET_COLORS = {
    balanced: { color: "#1d3557", bgcolor: "#16243a" },
    strict_safe: { color: "#1b4332", bgcolor: "#132a1f" },
    unleashed: { color: "#6a1b2a", bgcolor: "#3a121b" },
};

app.registerExtension({
    name: "UniversalLoRAHub.UI",
    async nodeCreated(node) {
        if (
            node.comfyClass !== "UniversalLoRAHub" &&
            node.comfyClass !== "UniversalLoRAFilter"
        ) {
            return;
        }
        const presetWidget = node.widgets?.find((w) => w.name === "preset");
        const applyTint = (val) => {
            const theme = PRESET_COLORS[val] || PRESET_COLORS.balanced;
            node.color = theme.color;
            node.bgcolor = theme.bgcolor;
            node.setDirtyCanvas(true, true);
        };
        if (presetWidget) {
            applyTint(presetWidget.value);
            const origCb = presetWidget.callback;
            presetWidget.callback = function (val) {
                applyTint(val);
                if (origCb) return origCb.apply(this, arguments);
            };
        }
    },
});
