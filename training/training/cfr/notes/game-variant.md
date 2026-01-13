# How the Variant of Poker Works

## Important Notes
- Each player is dealt 3 cards and places down 1 card on Board
- Dealer deals 2 cards once Pre-Flop Complete

## Actions for out Player
Our player has these actions available to make at each round 

- ```Check``` - Bet 0 to stay in round
- ```Call``` - Bet minimum amount to stay in round
- ```Fold``` - Exit round
- ```Raise``` - Increase bet by X amount

We'll define three different Raise Amounts
- ```Raise:Pot-Sized```
- ```Raise:2x-Pot```
- ```Raise:4x-Pot```
- ```Raise:Wealth/2```

## Flow
```mermaid
flowchart TB
    A(Dealer Small Blind) --> B(Player Big Blind)
    B --> a(Hole Cards Revealed)
    a --> C(Dealer Bet)
    C --> D(Player Bet) --> C

    C --> E{Bets Match}
    D --> E

    E --> F(Deal Flop)

    F --> G(Player Discards)
    G --> H(Dealer Discards)

    H --> I(Player Bets)
    I --> J(Dealer Bets) --> I

    I --> K{Bets Match}
    J --> K

    K --> L(Deal turn)

    L --> M(Player Bets)
    M --> N(Dealer Bets) --> M

    M --> O{Bets Match}
    N --> O

    O --> P(Deal River)

    P --> Q(Player Bets)
    Q --> R(Dealer Bets) --> Q

    Q --> S{Bets Match}
    R --> S

    S --> Z(Showdown)
```