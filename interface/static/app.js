document.addEventListener("DOMContentLoaded", function() {
    var refreshBanner = document.getElementById("refresh-banner");
    var refreshAcceptBtn = document.getElementById("refresh-accept-btn");
    var refreshDeclineBtn = document.getElementById("refresh-decline-btn");
    var refreshStatusText = document.getElementById("refresh-status-text");
    
    function checkRefreshStatus() {
        fetch("/api/refresh-status")
            .then(function(response) { return response.json(); })
            .then(function(data) {
                if (data.should_prompt && !data.is_refreshing) {
                    refreshBanner.style.display = "block";
                } else if (data.is_refreshing) {
                    refreshBanner.style.display = "block";
                    refreshStatusText.innerText = "Downloading new data... Please wait.";
                    refreshAcceptBtn.style.display = "none";
                    refreshDeclineBtn.style.display = "none";
                    setTimeout(checkRefreshStatus, 5000);
                } else {
                    refreshBanner.style.display = "none";
                }
            })
            .catch(function(error) { console.error("Error checking refresh status:", error); });
    }
    
    checkRefreshStatus();
    
    if (refreshAcceptBtn) {
        refreshAcceptBtn.addEventListener("click", function() {
            fetch("/api/refresh-accept", { method: "POST" })
                .then(function() { checkRefreshStatus(); });
        });
    }
    
    if (refreshDeclineBtn) {
        refreshDeclineBtn.addEventListener("click", function() {
            fetch("/api/refresh-decline", { method: "POST" })
                .then(function() { refreshBanner.style.display = "none"; });
        });
    }
    
    var searchForm = document.getElementById("search-form");
    if (searchForm) {
        searchForm.addEventListener("submit", function() {
            var spinner = document.getElementById("loading-spinner");
            var btn = document.getElementById("submit-btn");
            if (spinner) spinner.style.display = "inline-block";
            if (btn) btn.disabled = true;
        });
    }
});
