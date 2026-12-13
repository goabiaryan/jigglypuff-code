terraform {
  required_version = ">= 1.5.0"

  required_providers {
    lambdalabs = {
      source  = "elct9620/lambdalabs"
      version = "~> 0.8.2"
    }
  }
}

provider "lambdalabs" {}
