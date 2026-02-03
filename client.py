import requests
import time
import os
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.live import Live
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich import box
from rich.text import Text
import click

console = Console()

API_BASE_URL = os.getenv("API_URL", "http://localhost:8000")


class AMLClient:
    def __init__(self, base_url=API_BASE_URL):
        self.base_url = base_url
        self.console = Console()
    
    def upload_file(self, file_path: str):
        """Upload CSV file to the server"""
        if not os.path.exists(file_path):
            self.console.print(f"[red]Error: File {file_path} not found[/red]")
            return None
        
        self.console.print(f"[cyan]Uploading {file_path}...[/cyan]")
        
        try:
            with open(file_path, 'rb') as f:
                files = {'file': (os.path.basename(file_path), f, 'text/csv')}
                response = requests.post(f"{self.base_url}/api/upload", files=files)
                response.raise_for_status()
                
                data = response.json()
                job_id = data['job_id']
                
                self.console.print(f"[green]✓ Upload started[/green]")
                self.console.print(f"Job ID: {job_id}")
                self.console.print(f"Total records: {data['total_records']}")
                
                return job_id
        
        except Exception as e:
            self.console.print(f"[red]Error uploading file: {e}[/red]")
            return None
    
    def monitor_job(self, job_id: str):
        """Monitor upload job progress"""
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        ) as progress:
            
            task = progress.add_task("[cyan]Uploading...", total=100)
            
            while True:
                try:
                    response = requests.get(f"{self.base_url}/api/jobs/{job_id}")
                    response.raise_for_status()
                    data = response.json()
                    
                    status = data['status']
                    total = data['total_records']
                    processed = data['processed_records']
                    
                    if total > 0:
                        percentage = (processed / total) * 100
                        progress.update(task, completed=percentage)
                    
                    if status == "COMPLETED":
                        progress.update(task, completed=100)
                        self.console.print(f"[green]✓ Upload completed![/green]")
                        self.console.print(f"[yellow]⚠ Remember to run 'predict' to calculate risk scores[/yellow]")
                        break
                    elif status.startswith("FAILED"):
                        self.console.print(f"[red]✗ Upload failed: {status}[/red]")
                        break
                    
                    time.sleep(2)
                
                except Exception as e:
                    self.console.print(f"[red]Error monitoring job: {e}[/red]")
                    break
    
    def run_prediction(self, limit: int = None):
        """Trigger risk scoring for unscored transactions"""
        self.console.print("[cyan]Starting risk scoring...[/cyan]")
        
        try:
            params = {}
            if limit:
                params['limit'] = limit
            
            response = requests.post(f"{self.base_url}/api/predict/run", params=params)
            response.raise_for_status()
            
            self.console.print("[green]✓ Risk scoring started[/green]")
            self.console.print("[dim]Use 'predict-status' to check progress[/dim]")
            
        except Exception as e:
            self.console.print(f"[red]Error starting prediction: {e}[/red]")
    
    def show_prediction_status(self):
        """Show prediction status"""
        try:
            response = requests.get(f"{self.base_url}/api/predict/status")
            response.raise_for_status()
            data = response.json()
            
            # Create status table
            table = Table(show_header=False, box=box.ROUNDED)
            table.add_column("Metric", style="cyan bold")
            table.add_column("Value", style="white")
            
            table.add_row("Total Transactions", f"{data['total_transactions']:,}")
            table.add_row("Scored Transactions", f"[green]{data['scored_transactions']:,}[/green]")
            table.add_row("Unscored Transactions", f"[yellow]{data['unscored_transactions']:,}[/yellow]")
            table.add_row("Completion", f"{data['completion_percentage']}%")
            
            self.console.print(Panel(table, title="Prediction Status", border_style="blue"))
            
            if data['unscored_transactions'] > 0:
                self.console.print(f"[yellow]⚠ Run 'python client.py predict' to score remaining transactions[/yellow]")
            else:
                self.console.print(f"[green]✓ All transactions have been scored[/green]")
                
        except Exception as e:
            self.console.print(f"[red]Error fetching prediction status: {e}[/red]")
    
    def show_dashboard(self):
        """Display dashboard with statistics"""
        try:
            # Get stats
            stats_response = requests.get(f"{self.base_url}/api/dashboard/stats")
            stats_response.raise_for_status()
            stats = stats_response.json()
            
            # Get risk distribution
            risk_response = requests.get(f"{self.base_url}/api/dashboard/risk-distribution")
            risk_response.raise_for_status()
            risk_dist = risk_response.json()
            
            # Get suspicious transactions
            trans_response = requests.get(f"{self.base_url}/api/dashboard/suspicious-transactions")
            trans_response.raise_for_status()
            transactions = trans_response.json()
            
            # Create layout
            layout = Layout()
            layout.split_column(
                Layout(name="header", size=3),
                Layout(name="stats", size=5),
                Layout(name="middle"),
                Layout(name="transactions")
            )
            
            # Header
            header_text = Text("AML RISK SCORING SYSTEM", style="bold white on blue", justify="center")
            layout["header"].update(Panel(header_text, style="blue"))
            
            # Stats cards
            stats_table = Table.grid(padding=1)
            stats_table.add_column(justify="center")
            stats_table.add_column(justify="center")
            stats_table.add_column(justify="center")
            stats_table.add_column(justify="center")
            
            stats_table.add_row(
                f"[cyan]Total Transactions[/cyan]\n[bold white]{stats['total_transactions']:,}[/bold white]",
                f"[yellow]Suspicious Accounts[/yellow]\n[bold white]{stats['suspicious_accounts']:,}[/bold white]",
                f"[red]High Risk Alerts[/red]\n[bold white]{stats['high_risk_alerts']:,}[/bold white]",
                f"[green]Model Accuracy[/green]\n[bold white]{stats['model_accuracy']}%[/bold white]"
            )
            layout["stats"].update(Panel(stats_table, title="Dashboard Statistics", border_style="blue"))
            
            # Risk distribution
            layout["middle"].split_row(
                Layout(name="risk_dist"),
                Layout(name="risk_legend")
            )
            
            risk_table = Table(title="Risk Distribution", box=box.ROUNDED)
            risk_table.add_column("Level", style="cyan")
            risk_table.add_column("Percentage", justify="right")
            risk_table.add_column("Bar", justify="left")
            
            colors = {
                "critical": "red",
                "high": "orange1",
                "medium": "yellow",
                "low": "green"
            }
            
            for level, pct in risk_dist.items():
                bar = "█" * int(pct / 2)
                color = colors.get(level, "white")
                risk_table.add_row(
                    level.upper(),
                    f"{pct}%",
                    f"[{color}]{bar}[/{color}]"
                )
            
            layout["risk_dist"].update(Panel(risk_table, border_style="cyan"))
            
            # Risk legend
            legend_table = Table(show_header=False, box=box.SIMPLE)
            legend_table.add_column(style="bold")
            legend_table.add_row(f"[red]●[/red] Critical", f"{risk_dist.get('critical', 0)}%")
            legend_table.add_row(f"[orange1]●[/orange1] High", f"{risk_dist.get('high', 0)}%")
            legend_table.add_row(f"[yellow]●[/yellow] Medium", f"{risk_dist.get('medium', 0)}%")
            legend_table.add_row(f"[green]●[/green] Low", f"{risk_dist.get('low', 0)}%")
            
            layout["risk_legend"].update(Panel(legend_table, title="Legend", border_style="cyan"))
            
            # Suspicious transactions
            trans_table = Table(title="Suspicious Transactions", box=box.ROUNDED)
            trans_table.add_column("Account ID", style="cyan")
            trans_table.add_column("Amount", justify="right")
            trans_table.add_column("Currency")
            trans_table.add_column("Risk Score", justify="right")
            trans_table.add_column("Flag", justify="center")
            
            for trans in transactions[:10]:
                flag_color = "red" if trans['flag'] == "CRITICAL" else "orange1"
                trans_table.add_row(
                    trans['account_id'],
                    f"${trans['amount']:,.2f}" if trans['currency'] == 'US Dollar' else f"{trans['amount']:,.2f}",
                    trans['currency'][:3].upper(),
                    f"{trans['risk_score']:.2f}",
                    f"[{flag_color}]{trans['flag']}[/{flag_color}]"
                )
            
            layout["transactions"].update(Panel(trans_table, border_style="yellow"))
            
            # Display
            self.console.print(layout)
            
        except Exception as e:
            self.console.print(f"[red]Error displaying dashboard: {e}[/red]")
    
    def show_account_details(self, account_id: str):
        """Show details for a specific account"""
        try:
            response = requests.get(f"{self.base_url}/api/account/{account_id}/details")
            response.raise_for_status()
            data = response.json()
            
            # Account info
            info_table = Table(show_header=False, box=box.ROUNDED)
            info_table.add_column("Field", style="cyan bold")
            info_table.add_column("Value")
            
            risk_color = "red" if data['risk_level'] in ['CRITICAL', 'HIGH'] else "yellow" if data['risk_level'] == 'MEDIUM' else "green"
            
            info_table.add_row("Account ID:", data['account_id'])
            info_table.add_row("Risk Score:", f"{data['risk_score']:.2f}")
            info_table.add_row("Risk Level:", f"[{risk_color}]{data['risk_level']}[/{risk_color}]")
            
            self.console.print(Panel(info_table, title="Account Risk Details", border_style="blue"))
            
            # Recent transactions
            trans_table = Table(title="Recent Transactions", box=box.ROUNDED)
            trans_table.add_column("Timestamp")
            trans_table.add_column("To Account", style="cyan")
            trans_table.add_column("Amount", justify="right")
            trans_table.add_column("Currency")
            trans_table.add_column("Risk Score", justify="right")
            
            for trans in data['recent_transactions']:
                trans_table.add_row(
                    trans['timestamp'],
                    trans['to_account'],
                    f"{trans['amount']:,.2f}",
                    trans['currency'],
                    f"{trans['risk_score']:.2f}"
                )
            
            self.console.print(trans_table)
            
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                self.console.print(f"[red]Account {account_id} not found[/red]")
            else:
                self.console.print(f"[red]Error: {e}[/red]")
        except Exception as e:
            self.console.print(f"[red]Error fetching account details: {e}[/red]")
    
    def show_network(self, account_id: str = None):
        """Show transaction network"""
        try:
            url = f"{self.base_url}/api/network/connections"
            if account_id:
                url += f"?account_id={account_id}"
            
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()
            
            self.console.print(Panel(
                f"[cyan]Transaction Network[/cyan]\n"
                f"Nodes: {len(data['nodes'])}\n"
                f"Connections: {len(data['edges'])}",
                title="Network Statistics",
                border_style="green"
            ))
            
            # Show top connections
            edges_sorted = sorted(data['edges'], key=lambda x: x['risk_score'], reverse=True)[:10]
            
            network_table = Table(title="High Risk Connections", box=box.ROUNDED)
            network_table.add_column("From Account", style="cyan")
            network_table.add_column("To Account", style="yellow")
            network_table.add_column("Risk Score", justify="right")
            
            for edge in edges_sorted:
                network_table.add_row(
                    edge['from'],
                    edge['to'],
                    f"{edge['risk_score']:.2f}"
                )
            
            self.console.print(network_table)
            
        except Exception as e:
            self.console.print(f"[red]Error fetching network data: {e}[/red]")
    
    def clear_data(self):
        """Clear all data from database"""
        confirm = click.confirm("Are you sure you want to clear all data?", default=False)
        if confirm:
            try:
                response = requests.delete(f"{self.base_url}/api/data/clear")
                response.raise_for_status()
                self.console.print("[green]✓ All data cleared successfully[/green]")
            except Exception as e:
                self.console.print(f"[red]Error clearing data: {e}[/red]")


@click.group()
def cli():
    """AML Risk Scoring System - Terminal Client"""
    pass


@cli.command()
@click.argument('file_path', type=click.Path(exists=True))
@click.option('--monitor', is_flag=True, help='Monitor upload progress')
def upload(file_path, monitor):
    """Upload transaction data CSV file (raw data only)"""
    client = AMLClient()
    job_id = client.upload_file(file_path)
    
    if job_id and monitor:
        client.monitor_job(job_id)


@cli.command()
@click.argument('job_id')
def status(job_id):
    """Check upload job status"""
    client = AMLClient()
    client.monitor_job(job_id)


@cli.command()
@click.option('--limit', '-l', type=int, help='Limit number of transactions to score')
def predict(limit):
    """Run risk scoring on unscored transactions"""
    client = AMLClient()
    client.run_prediction(limit)


@cli.command(name='predict-status')
def predict_status():
    """Check prediction status"""
    client = AMLClient()
    client.show_prediction_status()


@cli.command()
def dashboard():
    """Display AML dashboard"""
    client = AMLClient()
    client.show_dashboard()


@cli.command()
@click.argument('account_id')
def account(account_id):
    """Show account risk details"""
    client = AMLClient()
    client.show_account_details(account_id)


@cli.command()
@click.option('--account', '-a', help='Filter by account ID')
def network(account):
    """Show transaction network"""
    client = AMLClient()
    client.show_network(account)


@cli.command()
def clear():
    """Clear all data from database"""
    client = AMLClient()
    client.clear_data()


@cli.command()
@click.option('--interval', '-i', default=5, help='Refresh interval in seconds')
def watch(interval):
    """Watch dashboard with auto-refresh"""
    client = AMLClient()
    
    try:
        while True:
            os.system('clear' if os.name == 'posix' else 'cls')
            client.show_dashboard()
            console.print(f"\n[dim]Refreshing every {interval} seconds. Press Ctrl+C to stop.[/dim]")
            time.sleep(interval)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped watching[/yellow]")


if __name__ == "__main__":
    cli()