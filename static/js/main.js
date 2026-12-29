/**
 * Main frontend interactivity for CropCare AI
 * Handles sidebar mobile drawer, drag-and-drop leaf upload, camera input,
 * inline farmer quick-registration, and dynamic billing calculations.
 */

document.addEventListener("DOMContentLoaded", () => {
  // Section & Page Transition Loading Animations
  const topProgress = document.getElementById("ccTopProgress");
  const sectionLoader = document.getElementById("ccSectionLoader");
  const loaderLabel = document.getElementById("ccLoaderLabel");
  const inlineSpinner = document.getElementById("ccInlineSwitchSpinner");
  let tabPulseTimer = null;
  let loaderSafetyTimer = null;

  function showPageLoader(showModalOverlay = true, customText = "", timeoutMs = 15000) {
    clearTimeout(loaderSafetyTimer);
    if (loaderLabel) {
      const def = loaderLabel.getAttribute("data-default") || "Loading Section...";
      loaderLabel.textContent = customText || def;
    }
    if (topProgress) {
      topProgress.classList.remove("done");
      topProgress.classList.add("active");
    }
    if (inlineSpinner) {
      inlineSpinner.classList.remove("d-none");
      inlineSpinner.classList.add("d-inline-flex");
    }
    if (sectionLoader && showModalOverlay) {
      sectionLoader.classList.add("visible");
    }
    loaderSafetyTimer = setTimeout(hidePageLoader, timeoutMs);
  }

  function hidePageLoader() {
    clearTimeout(loaderSafetyTimer);
    if (topProgress) {
      topProgress.classList.remove("active");
      topProgress.classList.add("done");
      setTimeout(() => topProgress.classList.remove("done"), 250);
    }
    if (inlineSpinner) {
      inlineSpinner.classList.add("d-none");
      inlineSpinner.classList.remove("d-inline-flex");
    }
    if (sectionLoader) {
      sectionLoader.classList.remove("visible");
    }
    if (loaderLabel) {
      const def = loaderLabel.getAttribute("data-default");
      if (def) loaderLabel.textContent = def;
    }
  }

  window.addEventListener("pageshow", hidePageLoader);
  window.addEventListener("pagehide", hidePageLoader);

  // Trigger smooth loading transition on internal navigation / sidebar / language links
  document.addEventListener("click", (ev) => {
    const link = ev.target.closest("a[href]");
    if (!link) return;
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    const href = (link.getAttribute("href") || "").trim();
    const lowHref = href.toLowerCase();
    if (
      !href ||
      href.startsWith("#") ||
      lowHref.startsWith("javascript:") ||
      lowHref.startsWith("mailto:") ||
      lowHref.startsWith("tel:") ||
      link.hasAttribute("download") ||
      link.hasAttribute("data-no-loader") ||
      link.getAttribute("target") === "_blank" ||
      link.getAttribute("data-bs-toggle") ||
      lowHref.includes("/download") ||
      lowHref.includes("receipt") ||
      lowHref.endsWith(".pdf")
    ) {
      return;
    }
    try {
      const targetUrl = new URL(link.href, window.location.origin);
      if (targetUrl.origin === window.location.origin) {
        const cleanLabel = (link.textContent || "").replace(/\s+/g, " ").trim();
        const defText = (loaderLabel && loaderLabel.getAttribute("data-default")) || "Loading...";
        const label = cleanLabel && cleanLabel.length <= 36 ? `${cleanLabel}...` : defText;
        showPageLoader(true, label, 12000);
      }
    } catch (_err) {
      /* ignore malformed URLs */
    }
  });

  // Trigger smooth loading pulse on form submissions (excluding AJAX and file-download forms)
  document.addEventListener("submit", (ev) => {
    const form = ev.target;
    if (!form) return;
    const action = (form.getAttribute("action") || "").toLowerCase();
    if (
      form.id === "quickFarmerForm" ||
      form.id === "ccWaReceiptForm" ||
      form.hasAttribute("data-no-loader") ||
      action.includes("receipt") ||
      action.includes("/download")
    ) {
      return;
    }
    const isAnalyze = form.id === "analyzeLeafForm";
    const busyMsg =
      isAnalyze && window.CC_I18N && window.CC_I18N.analyzingText
        ? window.CC_I18N.analyzingText
        : "";
    showPageLoader(true, busyMsg, isAnalyze ? 60000 : 12000);
  });

  // Smooth shimmer animation when switching Upload scan mode pills
  document.querySelectorAll('input[name="scan_mode"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      const box = radio.closest(".agri-card") || radio.closest("form");
      if (box) {
        box.classList.remove("cc-tab-transitioning");
        void box.offsetWidth;
        box.classList.add("cc-tab-transitioning");
      }
      if (topProgress) {
        topProgress.classList.remove("done");
        topProgress.classList.add("active");
        clearTimeout(tabPulseTimer);
        tabPulseTimer = setTimeout(hidePageLoader, 240);
      }
    });
  });

  // Ensure every Bootstrap modal is a direct child of <body> so no parent stacking context or overflow clips it
  document.querySelectorAll(".modal").forEach((modalEl) => {
    if (modalEl.parentElement !== document.body) {
      document.body.appendChild(modalEl);
    }
  });

  // Sync Bootstrap nav tabs with URL hash and animate section transitions
  const adminTabButtons = document.querySelectorAll('#adminMgmtTabs button[data-bs-toggle="pill"]');
  if (adminTabButtons.length > 0 && window.bootstrap) {
    const hash = window.location.hash;
    if (hash) {
      const targetTab = document.querySelector(`#adminMgmtTabs button[data-bs-target="${hash}"]`);
      if (targetTab) {
        bootstrap.Tab.getOrCreateInstance(targetTab).show();
      }
    }
    adminTabButtons.forEach((btn) => {
      btn.addEventListener("show.bs.tab", (ev) => {
        if (topProgress) {
          topProgress.classList.remove("done");
          topProgress.classList.add("active");
        }
        if (inlineSpinner) {
          inlineSpinner.classList.remove("d-none");
          inlineSpinner.classList.add("d-inline-flex");
        }
        const targetId = ev.target.getAttribute("data-bs-target");
        const pane = targetId ? document.querySelector(targetId) : null;
        if (pane) {
          pane.classList.remove("cc-tab-transitioning");
          void pane.offsetWidth;
          pane.classList.add("cc-tab-transitioning");
        }
      });
      btn.addEventListener("shown.bs.tab", (ev) => {
        const target = ev.target.getAttribute("data-bs-target");
        if (target) {
          history.replaceState(null, "", target);
        }
        clearTimeout(tabPulseTimer);
        tabPulseTimer = setTimeout(hidePageLoader, 220);
      });
    });
  }

  // Mobile sidebar drawer open/close with backdrop + Escape support
  const sidebarToggle = document.getElementById("sidebarToggleBtn");
  const sidebarClose = document.getElementById("sidebarCloseBtn");
  const sidebarBackdrop = document.getElementById("ccSidebarBackdrop");
  const sidebar = document.getElementById("appSidebar");

  function closeMobileSidebar() {
    if (sidebar) sidebar.classList.remove("show");
    if (sidebarBackdrop) sidebarBackdrop.classList.remove("show");
  }

  function openMobileSidebar() {
    if (sidebar) sidebar.classList.add("show");
    if (sidebarBackdrop) sidebarBackdrop.classList.add("show");
  }

  if (sidebarToggle && sidebar) {
    sidebarToggle.addEventListener("click", () => {
      if (sidebar.classList.contains("show")) {
        closeMobileSidebar();
      } else {
        openMobileSidebar();
      }
    });
  }
  if (sidebarClose) {
    sidebarClose.addEventListener("click", closeMobileSidebar);
  }
  if (sidebarBackdrop) {
    sidebarBackdrop.addEventListener("click", closeMobileSidebar);
  }
  if (sidebar) {
    sidebar.querySelectorAll("a.sidebar-link").forEach((lnk) => {
      lnk.addEventListener("click", () => {
        if (window.innerWidth < 992) closeMobileSidebar();
      });
    });
  }
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") closeMobileSidebar();
  });

  // Drag & Drop + Preview on Upload Page
  const dropzone = document.getElementById("leafDropzone");
  const fileInput = document.getElementById("leafImageInput");
  const cameraInput = document.getElementById("leafCameraInput");
  const cameraTriggerBtn = document.getElementById("cameraCaptureBtn");
  const previewContainer = document.getElementById("imagePreviewContainer");
  const previewImg = document.getElementById("imagePreviewTag");
  const fileMetaBadge = document.getElementById("fileMetaBadge");
  const uploadForm = document.getElementById("analyzeLeafForm");
  const analyzeSubmitBtn = document.getElementById("analyzeSubmitBtn");

  function validateAndPreviewFile(file, sourceInput) {
    if (!file) return false;
    const validTypes = ["image/jpeg", "image/png", "image/jpg"];
    const ext = file.name.split(".").pop().toLowerCase();
    if (!validTypes.includes(file.type) && !["jpg", "jpeg", "png"].includes(ext)) {
      alert((window.CC_I18N && window.CC_I18N.unsupportedImgAlert) || "Unsupported format. Please select a JPG, JPEG, or PNG leaf image.");
      if (sourceInput) sourceInput.value = "";
      return false;
    }
    if (file.size > 10 * 1024 * 1024) {
      alert("Image exceeds the 10 MB size limit.");
      if (sourceInput) sourceInput.value = "";
      return false;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      if (previewImg && previewContainer) {
        previewImg.src = e.target.result;
        previewContainer.classList.remove("d-none");
      }
      if (fileMetaBadge) {
        const kb = Math.round(file.size / 1024);
        fileMetaBadge.textContent = `${file.name} (${kb} KB)`;
      }
    };
    reader.readAsDataURL(file);
    return true;
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", (e) => {
      if (e.target.closest("button")) return;
      fileInput.click();
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer.files;
      if (files && files.length > 0) {
        const dt = new DataTransfer();
        dt.items.add(files[0]);
        fileInput.files = dt.files;
        validateAndPreviewFile(files[0], fileInput);
      }
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        validateAndPreviewFile(fileInput.files[0], fileInput);
      }
    });
  }

  if (cameraTriggerBtn && cameraInput && fileInput) {
    cameraTriggerBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      cameraInput.click();
    });
    cameraInput.addEventListener("change", () => {
      if (cameraInput.files && cameraInput.files[0]) {
        const dt = new DataTransfer();
        dt.items.add(cameraInput.files[0]);
        fileInput.files = dt.files;
        validateAndPreviewFile(cameraInput.files[0], cameraInput);
      }
    });
  }

  // Auto-select farmer's default crop when farmer changes & toggle custom crop input on Upload page
  const farmerSelect = document.getElementById("farmerSelect");
  const cropSelect = document.getElementById("cropSelect");
  const customCropWrapper = document.getElementById("customCropWrapper");
  const customCropInput = document.getElementById("customCropInput");

  function syncCustomCropVisibility() {
    if (!cropSelect || !customCropWrapper || !customCropInput) return;
    const isCustom = cropSelect.value === "__custom__";
    customCropWrapper.classList.toggle("d-none", !isCustom);
    customCropInput.required = isCustom;
    if (!isCustom) customCropInput.value = "";
  }

  if (cropSelect && customCropWrapper) {
    cropSelect.addEventListener("change", syncCustomCropVisibility);
    syncCustomCropVisibility();
  }

  if (farmerSelect && cropSelect) {
    farmerSelect.addEventListener("change", () => {
      if (cropSelect.value === "__custom__") return;
      const selectedOpt = farmerSelect.options[farmerSelect.selectedIndex];
      const farmerCrop = selectedOpt ? selectedOpt.getAttribute("data-crop") : "";
      if (farmerCrop) {
        for (const opt of cropSelect.options) {
          if (opt.value === farmerCrop) {
            cropSelect.value = farmerCrop;
            break;
          }
        }
      }
      syncCustomCropVisibility();
    });
  }

  if (uploadForm && analyzeSubmitBtn) {
    uploadForm.addEventListener("submit", () => {
      analyzeSubmitBtn.disabled = true;
      const busyMsg = (window.CC_I18N && window.CC_I18N.analyzingText) || "Analyzing Leaf & Calculating Severity...";
      analyzeSubmitBtn.innerHTML =
        `<span class="spinner-border spinner-border-sm me-2"></span>${busyMsg}`;
    });
  }

  // Quick Farmer Registration inside Upload modal
  const quickFarmerForm = document.getElementById("quickFarmerForm");
  if (quickFarmerForm && farmerSelect) {
    quickFarmerForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const errBox = document.getElementById("quickFarmerError");
      if (errBox) errBox.classList.add("d-none");
      try {
        const formData = new FormData(quickFarmerForm);
        const resp = await fetch(quickFarmerForm.action, {
          method: "POST",
          headers: { "X-Requested-With": "XMLHttpRequest" },
          body: formData,
        });
        const payload = await resp.json();
        if (!resp.ok || !payload.success) {
          throw new Error(payload.error || "Could not register farmer.");
        }
        const f = payload.farmer;
        const opt = document.createElement("option");
        opt.value = f.id;
        opt.setAttribute("data-crop", f.crop);
        opt.textContent = `${f.farmer_name} — ${f.village} (${f.crop})`;
        opt.selected = true;
        farmerSelect.appendChild(opt);
        farmerSelect.dispatchEvent(new Event("change"));
        quickFarmerForm.reset();
        const modalEl = document.getElementById("quickFarmerModal");
        if (modalEl && window.bootstrap) {
          bootstrap.Modal.getInstance(modalEl).hide();
        }
      } catch (err) {
        if (errBox) {
          errBox.textContent = err.message;
          errBox.classList.remove("d-none");
        }
      }
    });
  }

  // Dynamic Fertilizer Billing Calculator
  const billingTableBody = document.getElementById("billingItemsBody");
  const addBillRowBtn = document.getElementById("addBillRowBtn");
  const discountInput = document.getElementById("billDiscountInput");

  function recalculateBill() {
    if (!billingTableBody) return;
    let subtotal = 0;
    billingTableBody.querySelectorAll("tr").forEach((row) => {
      const select = row.querySelector(".bill-fert-select");
      const qtyInput = row.querySelector(".bill-qty-input");
      const priceCell = row.querySelector(".bill-unit-price");
      const totalCell = row.querySelector(".bill-line-total");
      const opt = select && select.options[select.selectedIndex];
      const price = opt ? parseFloat(opt.getAttribute("data-price") || "0") : 0;
      const qty = qtyInput ? parseFloat(qtyInput.value || "0") : 0;
      const lineTotal = price * (qty > 0 ? qty : 0);
      subtotal += lineTotal;
      if (priceCell) priceCell.textContent = `₹${price.toFixed(2)}`;
      if (totalCell) totalCell.textContent = `₹${lineTotal.toFixed(2)}`;
    });

    const discount = discountInput ? Math.max(0, parseFloat(discountInput.value || "0")) : 0;
    const taxable = Math.max(0, subtotal - discount);
    const gst = taxable * 0.05;
    const grandTotal = taxable + gst;

    const subEl = document.getElementById("billSubtotalDisplay");
    const gstEl = document.getElementById("billGstDisplay");
    const grandEl = document.getElementById("billTotalDisplay");
    if (subEl) subEl.textContent = `₹${subtotal.toFixed(2)}`;
    if (gstEl) gstEl.textContent = `₹${gst.toFixed(2)}`;
    if (grandEl) grandEl.textContent = `₹${grandTotal.toFixed(2)}`;
  }

  if (billingTableBody) {
    billingTableBody.addEventListener("change", recalculateBill);
    billingTableBody.addEventListener("input", recalculateBill);
    billingTableBody.addEventListener("click", (e) => {
      if (e.target.closest(".remove-bill-row")) {
        const rows = billingTableBody.querySelectorAll("tr");
        if (rows.length > 1) {
          e.target.closest("tr").remove();
          recalculateBill();
        }
      }
    });
    if (discountInput) discountInput.addEventListener("input", recalculateBill);
    if (addBillRowBtn) {
      addBillRowBtn.addEventListener("click", () => {
        const firstRow = billingTableBody.querySelector("tr");
        if (firstRow) {
          const clone = firstRow.cloneNode(true);
          clone.querySelector(".bill-qty-input").value = "1";
          billingTableBody.appendChild(clone);
          recalculateBill();
        }
      });
    }
    recalculateBill();
  }
});
