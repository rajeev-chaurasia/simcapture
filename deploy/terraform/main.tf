# One GPU machine for the capture runs: it renders the scenes in Isaac Sim on
# its L4 and is deleted afterwards. It deletes itself
# after 8 hours at most (or when preempted, if spot), so it cannot be left
# running. Every resource carries the simcapture label, which
# script/gcp_leftovers.sh checks after destroy.
terraform {
  required_version = ">= 1.9"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.0"
    }
  }
}

variable "project" { type = string }

variable "zone" {
  type    = string
  default = "us-central1-a"
}

variable "ssh_public_key" { type = string }

# Spot is cheaper but can be taken back mid-run; the corpus run that is
# published used an on-demand machine.
# The L4 comes with a g2 machine; a T4 is attached to an n1 machine instead.
variable "gpu" {
  type    = string
  default = "l4"
}

variable "spot" {
  type    = bool
  default = false
}

provider "google" {
  project = var.project
  default_labels = {
    simcapture = "true"
  }
}

resource "google_compute_instance" "gpu" {
  name         = "simcapture-gpu"
  machine_type = var.gpu == "l4" ? "g2-standard-8" : "n1-standard-8"

  dynamic "guest_accelerator" {
    for_each = var.gpu == "t4" ? [1] : []
    content {
      type  = "nvidia-tesla-t4"
      count = 1
    }
  }
  zone = var.zone

  boot_disk {
    auto_delete = true
    initialize_params {
      image = "projects/deeplearning-platform-release/global/images/family/pytorch-2-9-cu129-ubuntu-2204-nvidia-580"
      size  = 200
      type  = "pd-balanced"
    }
  }

  network_interface {
    network = "default"
    access_config {}
  }

  scheduling {
    provisioning_model          = var.spot ? "SPOT" : "STANDARD"
    preemptible                 = var.spot
    automatic_restart           = false
    on_host_maintenance         = "TERMINATE"
    instance_termination_action = "DELETE"
    max_run_duration {
      seconds = 28800
    }
  }

  # A key for this machine only; project-wide keys are not accepted on it.
  metadata = {
    ssh-keys               = "simcapture:${var.ssh_public_key}"
    block-project-ssh-keys = "true"
    install-nvidia-driver  = "True"
  }
}

output "ip" {
  value = google_compute_instance.gpu.network_interface[0].access_config[0].nat_ip
}
