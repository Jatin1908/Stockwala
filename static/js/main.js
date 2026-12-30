// Global Client-side Utilities — Stockwala AI

document.addEventListener("DOMContentLoaded", function () {
    // 1. Sidebar Toggle (Desktop collapse + Mobile drawer with backdrop)
    const menuToggle = document.getElementById("menu-toggle");
    const backdrop = document.getElementById("sidebar-backdrop");
    if (menuToggle) {
        menuToggle.addEventListener("click", function (e) {
            e.preventDefault();
            document.body.classList.toggle("sb-sidenav-toggled");
        });
    }
    if (backdrop) {
        backdrop.addEventListener("click", function () {
            document.body.classList.remove("sb-sidenav-toggled");
        });
    }

    // 2. Auto-dismiss flash alerts after 6 seconds
    document.querySelectorAll(".alert-dismissible").forEach(function (alertEl) {
        setTimeout(function () {
            if (!document.body.contains(alertEl)) return;
            try {
                const bsAlert = bootstrap.Alert.getOrCreateInstance(alertEl);
                bsAlert.close();
            } catch (e) {
                alertEl.style.transition = "opacity 0.4s ease";
                alertEl.style.opacity = "0";
                setTimeout(() => alertEl.remove(), 400);
            }
        }, 6000);
    });

    // 3. Loading Overlay on forms marked with data-loading-text
    const overlay = document.getElementById("loadingOverlay");
    const overlayText = document.getElementById("loadingOverlayText");
    document.querySelectorAll("form[data-loading-text]").forEach(function (form) {
        form.addEventListener("submit", function () {
            if (!form.checkValidity()) return;
            if (overlay && overlayText) {
                overlayText.textContent = form.getAttribute("data-loading-text");
                overlay.classList.add("active");
            }
            const submitBtn = form.querySelector("button[type='submit']");
            if (submitBtn) {
                submitBtn.disabled = true;
                const icon = submitBtn.querySelector("i");
                if (icon) icon.className = "fa-solid fa-spinner fa-spin me-2";
            }
        });
    });

    // 4. Reusable Confirmation Modal for destructive actions
    const confirmModalEl = document.getElementById("globalConfirmModal");
    let pendingForm = null;
    if (confirmModalEl && typeof bootstrap !== "undefined") {
        const confirmModal = new bootstrap.Modal(confirmModalEl);
        const titleEl = document.getElementById("confirmModalTitle");
        const bodyEl = document.getElementById("confirmModalMessage");
        const actionBtn = document.getElementById("confirmModalBtn");

        document.querySelectorAll("[data-confirm-message]").forEach(function (btn) {
            btn.addEventListener("click", function (e) {
                e.preventDefault();
                pendingForm = btn.closest("form");
                if (titleEl) titleEl.textContent = btn.getAttribute("data-confirm-title") || "Confirm Action";
                if (bodyEl) bodyEl.textContent = btn.getAttribute("data-confirm-message");
                confirmModal.show();
            });
        });

        if (actionBtn) {
            actionBtn.addEventListener("click", function () {
                confirmModal.hide();
                if (pendingForm) {
                    const formToSubmit = pendingForm;
                    pendingForm = null;
                    formToSubmit.submit();
                }
            });
        }
    }

    // 5. Password Visibility Toggles
    document.querySelectorAll("[data-toggle-password]").forEach(function (toggleBtn) {
        toggleBtn.addEventListener("click", function () {
            const targetId = toggleBtn.getAttribute("data-toggle-password");
            const input = document.getElementById(targetId);
            if (!input) return;
            const icon = toggleBtn.querySelector("i");
            if (input.type === "password") {
                input.type = "text";
                if (icon) icon.className = "fa-regular fa-eye-slash";
            } else {
                input.type = "password";
                if (icon) icon.className = "fa-regular fa-eye";
            }
        });
    });

    // 6. Topbar quick ticker jump search
    const quickSearchForm = document.getElementById("quickTickerForm");
    if (quickSearchForm) {
        quickSearchForm.addEventListener("submit", function (e) {
            e.preventDefault();
            const input = document.getElementById("quickTickerInput");
            const val = (input?.value || "").trim().toUpperCase();
            if (!val) return;
            window.location.href = `/stocks/${encodeURIComponent(val)}`;
        });
    }

    // 7. Global Chart.js dark SaaS defaults
    if (typeof Chart !== "undefined") {
        Chart.defaults.color = "#94A3B8";
        Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";
        Chart.defaults.plugins.tooltip.backgroundColor = "#0F172A";
        Chart.defaults.plugins.tooltip.titleColor = "#F8FAFC";
        Chart.defaults.plugins.tooltip.bodyColor = "#CBD5E1";
        Chart.defaults.plugins.tooltip.borderColor = "rgba(148, 163, 184, 0.25)";
        Chart.defaults.plugins.tooltip.borderWidth = 1;
        Chart.defaults.plugins.tooltip.padding = 10;
        Chart.defaults.plugins.tooltip.cornerRadius = 8;
    }
});

// Helper to expose CSRF token for optional fetch() calls
window.getCsrfToken = function () {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
};
